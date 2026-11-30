// v3: frames are streamed from the laptop over the USB-UART, NUC is applied on the FPGA,
// and the corrected frame plus the measured processing time are sent back.
//   PC -> FPGA: 0xA5, then N*N raw pixels, 16-bit little-endian, row-major
//   FPGA -> PC: 0x5A, 32-bit cycle count of the NUC pass (100 MHz clocks, little-endian),
//               then N*N corrected pixels, 16-bit little-endian, clamped to 0..65535
// The NUC pass is corrected = (raw * gain) >> 15 + offset, one pixel per clock, written
// back in place. gain/offset come from python/export_mem.py (gen/), same as the VGA design.
// LED0: receiving a frame, LED1: toggles once per corrected frame, LED2: sending.
`timescale 1ns / 1ps
module nuc_uart_top #(
    parameter CLKS_PER_BIT = 50  // 100 MHz / 2 Mbaud
) (
    input  wire       CLK100MHZ,
    input  wire       UART_TXD_IN,   // from the PC (FTDI TX)
    output wire       UART_RXD_OUT,  // to the PC (FTDI RX)
    output wire [2:0] LED
);
`include "params.vh"  // IMG_BITS (other entries are for the VGA design)

    localparam AW = 2 * IMG_BITS;  // pixel address width
    localparam integer NN = 2 ** AW;  // pixels per frame
    localparam GAIN_FRAC = 15;
    wire clk = CLK100MHZ;

    // ---------------- UART receiver, 8N1 ----------------
    reg [1:0] rx_s = 2'b11;
    always @(posedge clk) rx_s <= {rx_s[0], UART_TXD_IN};
    wire rx = rx_s[1];
    reg [7:0] rx_cnt = 0, rx_sh = 0, rx_byte = 0;
    reg [3:0] rx_bit = 0;
    reg rx_busy = 0, rx_valid = 0;
    always @(posedge clk) begin
        rx_valid <= 0;
        if (!rx_busy) begin
            if (!rx) begin  // start bit edge: wait half a bit to sample in the middle
                rx_busy <= 1;
                rx_cnt  <= CLKS_PER_BIT / 2;
                rx_bit  <= 0;
            end
        end else if (rx_cnt != 0) rx_cnt <= rx_cnt - 1'b1;
        else begin
            rx_cnt <= CLKS_PER_BIT - 1;
            rx_bit <= rx_bit + 1'b1;
            if (rx_bit == 0) begin
                if (rx) rx_busy <= 0;  // glitch, not a start bit
            end else if (rx_bit <= 8) rx_sh <= {rx, rx_sh[7:1]};  // LSB first
            else begin  // stop bit
                rx_busy <= 0;
                if (rx) begin
                    rx_valid <= 1;
                    rx_byte  <= rx_sh;
                end
            end
        end
    end

    // ---------------- UART transmitter, 8N1 ----------------
    reg [9:0] tx_sh = 10'h3FF;
    reg [3:0] tx_left = 0;
    reg [7:0] tx_cnt = 0, tx_data = 0;
    reg tx_go = 0;
    wire tx_ready = (tx_left == 0);
    always @(posedge clk)
        if (tx_left == 0) begin
            if (tx_go) begin
                tx_sh   <= {1'b1, tx_data, 1'b0};
                tx_left <= 10;
                tx_cnt  <= CLKS_PER_BIT - 1;
            end
        end else if (tx_cnt != 0) tx_cnt <= tx_cnt - 1'b1;
        else begin
            tx_sh   <= {1'b1, tx_sh[9:1]};
            tx_left <= tx_left - 1'b1;
            tx_cnt  <= CLKS_PER_BIT - 1;
        end
    assign UART_RXD_OUT = tx_sh[0];

    // ---------------- Memories ----------------
    localparam S_SYNC = 0, S_RX = 1, S_PROC = 2, S_HDR = 3, S_TX = 4;
    reg [2:0] st = S_SYNC;
    // one spare bit so a count can reach NN. p's initial value stops Vivado from pulling it into the
    // gain/offset ROMs as their address register (it then splits it, and cascaded RAMB36 pairs get
    // different copies: DRC REQP-1962).
    reg [AW:0] wcnt = 0, q = 0, p = 0;
    reg [7:0] lo_byte = 0;
    reg lo_phase = 0;

    // Simple dual-port RAM (Vivado's standard block-RAM template): one write port shared by the
    // UART (S_RX) and the NUC write-back (S_PROC), which never overlap; one read port for the NUC
    // pass (S_PROC) and the sender (S_TX).
    reg v1 = 0, vq = 0, v2 = 0, v3 = 0;  // NUC pipeline stage valid flags, addresses, result (used below)
    reg [AW-1:0] a1, aq, a2, a3;
    reg [15:0] cor3;
    (* ram_style = "block" *) reg [15:0] pix[0:NN-1];
    wire rx_we = (st == S_RX) && rx_valid && lo_phase;
    wire w_en = rx_we | v3;
    wire [AW-1:0] w_addr = (st == S_RX) ? wcnt[AW-1:0] : a3;
    wire [15:0] w_data = (st == S_RX) ? {rx_byte, lo_byte} : cor3;
    wire [AW-1:0] r_addr = (st == S_PROC) ? p[AW-1:0] : q[AW-1:0];
    reg [15:0] a_dout;
    always @(posedge clk) if (w_en) pix[w_addr] <= w_data;
    always @(posedge clk) a_dout <= pix[r_addr];

    (* rom_style = "block" *) reg [17:0] gain_mem[0:NN-1];
    (* rom_style = "block" *) reg [17:0] off_mem[0:NN-1];
    initial begin
        $readmemh("gain.mem", gain_mem);
        $readmemh("offset.mem", off_mem);
    end
    reg [17:0] g1, o1;
    always @(posedge clk) begin
        g1 <= gain_mem[p[AW-1:0]];
        o1 <= off_mem[p[AW-1:0]];
    end

    // Fabric registers between the memories and the DSP multiplier. Without them Vivado pulls the
    // memories' output registers into the DSP, the reads become asynchronous, and the memories
    // fall back to LUTs (64K x 16 of LUT-RAM does not fit). keep stops the pull.
    (* keep = "true" *) reg [15:0] a_q;
    (* keep = "true" *) reg [17:0] g_q;
    reg [17:0] o_q;
    always @(posedge clk) begin
        a_q <= a_dout;
        g_q <= g1;
        o_q <= o1;
    end

    // ---------------- NUC pipeline: 1 pixel per clock ----------------
    // edge k+1: read raw/gain/offset of pixel k; k+2: copy to a_q/g_q/o_q; k+3: multiply;
    // k+4: add + clamp; k+5: write back
    reg signed [34:0] prod2;
    reg signed [17:0] o2;
    wire signed [20:0] sum = (prod2 >>> GAIN_FRAC) + o2;
    always @(posedge clk) begin
        v1 <= (st == S_PROC) && (p < NN);
        a1 <= p[AW-1:0];
        vq <= v1;
        aq <= a1;
        v2 <= vq;
        a2 <= aq;
        prod2 <= $signed({1'b0, a_q}) * $signed(g_q);
        o2 <= o_q;
        v3 <= v2;
        a3 <= a2;
        cor3 <= (sum < 0) ? 16'd0 : (sum > 65535) ? 16'hFFFF : sum[15:0];
    end

    // ---------------- Control ----------------
    reg [31:0] cyc_run = 0, cycles = 0;
    reg [2:0] hb = 0;
    reg bp = 0, frame_tog = 0;
    always @(posedge clk) begin
        tx_go <= 0;
        case (st)
            S_SYNC:
            if (rx_valid && rx_byte == 8'hA5) begin
                st <= S_RX;
                wcnt <= 0;
                lo_phase <= 0;
            end
            S_RX:
            if (rx_valid) begin
                if (!lo_phase) begin
                    lo_byte  <= rx_byte;
                    lo_phase <= 1;
                end else begin  // high byte: the pixel is written this clock (a_we)
                    lo_phase <= 0;
                    wcnt <= wcnt + 1'b1;
                    if (wcnt == NN - 1) begin
                        st <= S_PROC;
                        p <= 0;
                        cyc_run <= 0;
                    end
                end
            end
            S_PROC: begin  // cycles = clocks from the first read to the last write-back
                cyc_run <= cyc_run + 1'b1;
                if (p < NN) p <= p + 1'b1;
                if (v3 && a3 == NN - 1) begin
                    cycles <= cyc_run + 1'b1;
                    frame_tog <= ~frame_tog;
                    st <= S_HDR;
                    hb <= 0;
                    q <= 0;
                    bp <= 0;
                end
            end
            S_HDR:
            if (tx_ready && !tx_go) begin
                tx_go <= 1;
                case (hb)
                    0: tx_data <= 8'h5A;
                    1: tx_data <= cycles[7:0];
                    2: tx_data <= cycles[15:8];
                    3: tx_data <= cycles[23:16];
                    default: tx_data <= cycles[31:24];
                endcase
                hb <= hb + 1'b1;
                if (hb == 4) st <= S_TX;
            end
            S_TX:
            if (tx_ready && !tx_go) begin  // a_dout already holds pix[q]: the UART is far slower
                tx_go <= 1;
                tx_data <= bp ? a_dout[15:8] : a_dout[7:0];
                bp <= ~bp;
                if (bp) begin
                    q <= q + 1'b1;
                    if (q == NN - 1) st <= S_SYNC;
                end
            end
            default: st <= S_SYNC;
        endcase
    end

    assign LED = {st == S_HDR || st == S_TX, frame_tog, st == S_RX};
endmodule
