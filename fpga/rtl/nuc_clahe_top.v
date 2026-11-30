// NUC followed by CLAHE, on frames streamed from the laptop over USB-UART.
//   PC -> FPGA: 0xA5, then N*N raw pixels, 16-bit little-endian, row-major
//   FPGA -> PC: 0x5A, three 32-bit clock counts (little-endian) for pass 1, 2 and 3, then N*N
//               CLAHE output pixels, 8-bit
// Pass 1 (1 pixel/clock): NUC, (raw*gain)>>15 + offset, clamp to 16 bit; 8-bit window
//         ((cor - CL_LO) * CL_MUL) >> 16; build the histogram of each of the 8x8 tiles.
// Pass 2 (2 x 256 clocks per tile): clip each histogram at CLIP, spread the excess as OpenCV does,
//         and turn its running sum into the tile's 256-entry look-up table.
// Pass 3 (1 pixel/clock): blend the 4 nearest tiles' tables bilinearly, round half to even.
// The result equals cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) on the 8-bit frame
// (python/clahe_model.py). LED0: receiving, LED1: toggles per frame, LED2: sending.
`timescale 1ns / 1ps
module nuc_clahe_top #(
    parameter CLKS_PER_BIT = 50  // 100 MHz / 2 Mbaud
) (
    input  wire       CLK100MHZ,
    input  wire       UART_TXD_IN,   // from the PC
    output wire       UART_RXD_OUT,  // to the PC
    output wire [2:0] LED
);
`include "params.vh"  // IMG_BITS, CL_LO, CL_MUL

    localparam AW = 2 * IMG_BITS;  // pixel address width
    localparam integer NN = 2 ** AW;
    localparam TSB = IMG_BITS - 3;  // tile size bits: the frame is 8 x 8 tiles
    localparam integer TS = 2 ** TSB;
    localparam integer CLIP = (2 * TS * TS / 256 > 0) ? 2 * TS * TS / 256 : 1;  // OpenCV: max(int(2.0*area/256), 1)
    localparam GAIN_FRAC = 15;
    localparam HW = (2 * TSB + 2 > 12) ? 2 * TSB + 2 : 12;  // histogram / running-sum width, holds TS*TS
    localparam signed [17:0] CLM = CL_MUL;
    wire clk = CLK100MHZ;

    // ---------------- UART ----------------
    wire rx_valid, tx_ready;
    wire [7:0] rx_byte;
    reg tx_go = 0;
    reg [7:0] tx_data = 0;
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) urx (.clk(clk), .rxd(UART_TXD_IN), .valid(rx_valid), .data(rx_byte));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) utx (
        .clk(clk), .go(tx_go), .data(tx_data), .ready(tx_ready), .txd(UART_RXD_OUT)
    );

    localparam S_SYNC = 0, S_RX = 1, S_P1 = 2, S_P2 = 3, S_P3 = 4, S_HDR = 5, S_TX = 6;
    reg [2:0] st = S_SYNC;
    // initial values keep these out of the memories' address registers (see nuc_uart_top.v, p)
    reg [AW:0] wcnt = 0, q = 0, p = 0;
    reg [7:0] lo_byte = 0;
    reg lo_phase = 0;

    // ---------------- Pass 1 pipeline registers (declared before the memories that use them) ----
    reg vn1 = 0, vn2 = 0, vn3 = 0, vn4 = 0, vn5 = 0, vn6 = 0, vn7 = 0, vn8 = 0;
    reg [AW-1:0] an1 = 0, an2 = 0, an3 = 0, an4 = 0, an5 = 0, an6 = 0, an7 = 0, an8 = 0;
    reg [7:0] v8n7 = 0;
    // ---------------- Pass 3 pipeline registers ----------------
    reg vm1 = 0, vm2 = 0, vm3 = 0, vm4 = 0, vm5 = 0, vm6 = 0, vm7 = 0;
    reg [AW-1:0] am1 = 0, am2 = 0, am3 = 0, am4 = 0, am5 = 0, am6 = 0, am7 = 0;
    reg [7:0] out7 = 0;

    // ---------------- Frame memory: simple dual port ----------------
    // write: raw from the UART (S_RX), the 8-bit value (pass 1), the CLAHE output (pass 3)
    // read : pass 1 and pass 3 at p, the sender at q
    (* ram_style = "block" *) reg [15:0] pix[0:NN-1];
    wire rx_we = (st == S_RX) && rx_valid && lo_phase;
    wire pw_en = rx_we | vn7 | vm7;
    wire [AW-1:0] pw_addr = (st == S_RX) ? wcnt[AW-1:0] : (st == S_P1) ? an7 : am7;
    wire [15:0] pw_data = (st == S_RX) ? {rx_byte, lo_byte} : (st == S_P1) ? {8'd0, v8n7} : {8'd0, out7};
    wire [AW-1:0] pr_addr = (st == S_P1 || st == S_P3) ? p[AW-1:0] : q[AW-1:0];
    reg [15:0] pr_data;
    always @(posedge clk) if (pw_en) pix[pw_addr] <= pw_data;
    always @(posedge clk) pr_data <= pix[pr_addr];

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

    // ---------------- Pass 1: NUC -> 8 bit -> histogram ----------------
    // Fabric registers between memories and DSPs keep the memories in block RAM (see nuc_uart_top.v).
    (* keep = "true" *) reg [15:0] r_q;
    (* keep = "true" *) reg [17:0] g_q;
    reg [17:0] o_q, o3;
    reg signed [34:0] prod3;
    reg [15:0] cor4;
    reg signed [17:0] d5;
    reg signed [35:0] sc6;
    wire signed [20:0] sum3 = (prod3 >>> GAIN_FRAC) + $signed(o3);
    wire signed [19:0] lvl6 = sc6 >>> 16;
    always @(posedge clk) begin
        vn1 <= (st == S_P1) && (p < NN);
        an1 <= p[AW-1:0];
        vn2 <= vn1; an2 <= an1;
        r_q <= pr_data; g_q <= g1; o_q <= o1;
        vn3 <= vn2; an3 <= an2;
        prod3 <= $signed({1'b0, r_q}) * $signed(g_q);
        o3 <= o_q;
        vn4 <= vn3; an4 <= an3;
        cor4 <= (sum3 < 0) ? 16'd0 : (sum3 > 65535) ? 16'hFFFF : sum3[15:0];
        vn5 <= vn4; an5 <= an4;
        d5 <= $signed({2'b0, cor4}) - CL_LO;
        vn6 <= vn5; an6 <= an5;
        sc6 <= d5 * CLM;
        vn7 <= vn6; an7 <= an6;
        v8n7 <= (lvl6 < 0) ? 8'd0 : (lvl6 > 255) ? 8'd255 : lvl6[7:0];
        vn8 <= vn7; an8 <= an7;
    end

    // tile of a pixel address {y, x}: {y / TS, x / TS}
    function [5:0] tile_of(input [AW-1:0] a);
        tile_of = {a[AW-1:AW-3], a[IMG_BITS-1:IMG_BITS-3]};
    endfunction

    // ---------------- Histogram memory: 64 tiles x 256 bins ----------------
    (* ram_style = "block" *) reg [HW-1:0] hist[0:64*256-1];
    integer hi_init;
    initial for (hi_init = 0; hi_init < 64 * 256; hi_init = hi_init + 1) hist[hi_init] = 0;
    // pass 2 control (declared here because the histogram ports use it)
    localparam P2A = 0, P2B = 1, P2C = 2, P2D = 3;
    reg [1:0] p2 = P2A;
    reg [6:0] t = 0;
    reg [8:0] i = 0;
    reg rv = 0;
    reg [7:0] j = 0;  // bin whose read data is in hr_data
    reg cw_en = 0;    // pass 2 clears bin {t, cw_bin} after reading it
    reg [7:0] cw_bin = 0;

    wire [13:0] hr_addr = (st == S_P1) ? {tile_of(an7), v8n7} : {t[5:0], i[7:0]};
    reg [HW-1:0] hr_data;
    always @(posedge clk) hr_data <= hist[hr_addr];

    // pass 1 read-modify-write: the bin read this clock may be the one written by the previous pixel
    // on the same edge as the read, so that pixel's new count is forwarded instead.
    reg [13:0] h8 = 0, lw_addr = 0;
    reg [HW-1:0] lw_val = 0;
    reg lw_v = 0;
    wire [HW-1:0] inc = ((lw_v && lw_addr == h8) ? lw_val : hr_data) + 1'b1;
    always @(posedge clk) begin
        h8 <= {tile_of(an7), v8n7};
        lw_v <= vn8 && (st == S_P1);
        lw_addr <= h8;
        lw_val <= inc;
    end
    wire hw_en = (st == S_P1) ? vn8 : cw_en;
    wire [13:0] hw_addr = (st == S_P1) ? h8 : {t[5:0], cw_bin};
    wire [HW-1:0] hw_data = (st == S_P1) ? inc : {HW{1'b0}};
    always @(posedge clk) if (hw_en) hist[hw_addr] <= hw_data;

    // ---------------- Pass 2: clip, redistribute, running sum -> look-up tables ----------------
    reg [8:0] step_rom[0:255];  // OpenCV's residual step: max(256 / residual, 1)
    integer si;
    initial begin
        step_rom[0] = 1;
        for (si = 1; si < 256; si = si + 1) step_rom[si] = 256 / si;
    end
    reg [HW-1:0] excess = 0, s_sum = 0;
    reg [HW-9:0] batch = 0;
    reg [7:0] residual = 0;
    reg [8:0] step = 1, ctr = 0, k = 0;
    reg lut_v = 0;      // s_sum holds the running sum through bin lut_bin
    reg [7:0] lut_bin = 0;
    wire [HW-1:0] over = (hr_data > CLIP) ? hr_data - CLIP : {HW{1'b0}};
    wire [HW-1:0] clipped = (hr_data > CLIP) ? CLIP : hr_data;
    wire bonus = (ctr == 0) && (k < residual);
    wire [HW+7:0] s255 = s_sum * 8'd255;
    wire [HW+7:0] lq = s255 >> (2 * TSB);
    wire [2*TSB-1:0] lr = s255[2*TSB-1:0];
    wire [7:0] lut_val = lq + ((lr > (1 << (2 * TSB - 1))) || (lr == (1 << (2 * TSB - 1)) && lq[0]));

    // 4 copies of the tables, so pass 3 reads the 4 neighbouring tiles in one clock
    (* ram_style = "block" *) reg [7:0] lut0[0:64*256-1];
    (* ram_style = "block" *) reg [7:0] lut1[0:64*256-1];
    (* ram_style = "block" *) reg [7:0] lut2[0:64*256-1];
    (* ram_style = "block" *) reg [7:0] lut3[0:64*256-1];
    wire [13:0] lw_a = {t[5:0], lut_bin};
    always @(posedge clk)
        if (lut_v) begin
            lut0[lw_a] <= lut_val;
            lut1[lw_a] <= lut_val;
            lut2[lw_a] <= lut_val;
            lut3[lw_a] <= lut_val;
        end

    // ---------------- Pass 3: bilinear blend of 4 tiles ----------------
    reg [7:0] v8m2 = 0;  // these address the tables: initial values keep them in the fabric
    reg [2:0] tx1 = 0, tx2 = 0, ty1 = 0, ty2 = 0;
    reg [TSB:0] wx2, wy2, wx3, wy3, wx4, wy4, wx5, wy5;
    reg [7:0] l11, l12, l21, l22;
    (* keep = "true" *) reg [7:0] k11, k12, k21, k22;
    reg [TSB+8:0] t1, t2;
    reg [2*TSB+9:0] num;
    wire [IMG_BITS:0] cx = am1[IMG_BITS-1:0] + TS / 2, cy = am1[AW-1:IMG_BITS] + TS / 2;
    wire [3:0] cxt = cx >> TSB, cyt = cy >> TSB;  // 0..8
    wire [7:0] oq = num >> (2 * TSB);
    wire [2*TSB-1:0] orr = num[2*TSB-1:0];
    always @(posedge clk) begin
        vm1 <= (st == S_P3) && (p < NN);
        am1 <= p[AW-1:0];
        // stage 2: tile coordinates (clamped to the frame) and weights of the far tiles
        vm2 <= vm1; am2 <= am1;
        v8m2 <= pr_data[7:0];
        tx1 <= (cxt == 0) ? 3'd0 : cxt - 1'b1;
        tx2 <= (cxt > 7) ? 3'd7 : cxt[2:0];
        ty1 <= (cyt == 0) ? 3'd0 : cyt - 1'b1;
        ty2 <= (cyt > 7) ? 3'd7 : cyt[2:0];
        wx2 <= cx[TSB-1:0];
        wy2 <= cy[TSB-1:0];
        // stage 3: read the 4 tables
        vm3 <= vm2; am3 <= am2; wx3 <= wx2; wy3 <= wy2;
        l11 <= lut0[{ty1, tx1, v8m2}];
        l12 <= lut1[{ty1, tx2, v8m2}];
        l21 <= lut2[{ty2, tx1, v8m2}];
        l22 <= lut3[{ty2, tx2, v8m2}];
        // stage 4: fabric copy (keeps the table outputs in block RAM)
        vm4 <= vm3; am4 <= am3; wx4 <= wx3; wy4 <= wy3;
        k11 <= l11; k12 <= l12; k21 <= l21; k22 <= l22;
        // stage 5: blend along x
        vm5 <= vm4; am5 <= am4; wx5 <= wx4; wy5 <= wy4;
        t1 <= k11 * (TS - wx4) + k12 * wx4;
        t2 <= k21 * (TS - wx4) + k22 * wx4;
        // stage 6: blend along y
        vm6 <= vm5; am6 <= am5;
        num <= t1 * (TS - wy5) + t2 * wy5;
        // stage 7: round half to even
        vm7 <= vm6; am7 <= am6;
        out7 <= oq + ((orr > (1 << (2 * TSB - 1))) || (orr == (1 << (2 * TSB - 1)) && oq[0]));
    end

    // ---------------- Control ----------------
    reg [31:0] c1 = 0, c2 = 0, c3 = 0;  // clocks spent in pass 1, 2, 3
    reg [3:0] hb = 0;
    reg frame_tog = 0;
    always @(posedge clk) begin
        tx_go <= 0;
        cw_en <= 0;
        lut_v <= 0;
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
                end else begin
                    lo_phase <= 0;
                    wcnt <= wcnt + 1'b1;
                    if (wcnt == NN - 1) begin
                        st <= S_P1;
                        p <= 0;
                        c1 <= 0; c2 <= 0; c3 <= 0;
                    end
                end
            end
            S_P1: begin
                c1 <= c1 + 1'b1;
                if (p < NN) p <= p + 1'b1;
                if (vn8 && an8 == NN - 1) begin  // last histogram write happens on this edge
                    st <= S_P2;
                    p2 <= P2A; t <= 0; i <= 0; rv <= 0; excess <= 0;
                end
            end
            S_P2: begin
                c2 <= c2 + 1'b1;
                case (p2)
                    P2A: begin  // read the 256 bins, sum what lies above the clip limit
                        if (i < 256) i <= i + 1'b1;
                        rv <= (i < 256);
                        if (rv) excess <= excess + over;
                        if (i == 256 && !rv) p2 <= P2B;
                    end
                    P2B: begin
                        batch <= excess >> 8;
                        residual <= excess[7:0];
                        step <= step_rom[excess[7:0]];
                        ctr <= 0; k <= 0; s_sum <= 0; i <= 0; rv <= 0;
                        p2 <= P2C;
                    end
                    P2C: begin  // read again: clip + spread + running sum; clear each bin for the next frame
                        if (i < 256) i <= i + 1'b1;
                        rv <= (i < 256);
                        j <= i[7:0];
                        if (rv) begin
                            s_sum <= s_sum + clipped + batch + bonus;
                            k <= k + bonus;
                            ctr <= (ctr == step - 1) ? 9'd0 : ctr + 1'b1;
                            lut_v <= 1;
                            lut_bin <= j;
                            cw_en <= 1;
                            cw_bin <= j;
                        end
                        if (i == 256 && !rv) p2 <= P2D;
                    end
                    P2D: begin  // the last table entry was written on the edge into this state
                        i <= 0; rv <= 0; excess <= 0;
                        p2 <= P2A;
                        if (t == 63) begin
                            st <= S_P3;
                            p <= 0;
                        end
                        t <= t + 1'b1;
                    end
                endcase
            end
            S_P3: begin
                c3 <= c3 + 1'b1;
                if (p < NN) p <= p + 1'b1;
                if (vm7 && am7 == NN - 1) begin  // last output pixel is written on this edge
                    st <= S_HDR;
                    hb <= 0;
                    q <= 0;
                    frame_tog <= ~frame_tog;
                end
            end
            S_HDR:
            if (tx_ready && !tx_go) begin
                tx_go <= 1;
                case (hb)
                    0: tx_data <= 8'h5A;
                    1: tx_data <= c1[7:0];   2: tx_data <= c1[15:8];  3: tx_data <= c1[23:16];  4: tx_data <= c1[31:24];
                    5: tx_data <= c2[7:0];   6: tx_data <= c2[15:8];  7: tx_data <= c2[23:16];  8: tx_data <= c2[31:24];
                    9: tx_data <= c3[7:0];  10: tx_data <= c3[15:8]; 11: tx_data <= c3[23:16];
                    default: tx_data <= c3[31:24];
                endcase
                hb <= hb + 1'b1;
                if (hb == 12) st <= S_TX;
            end
            S_TX:
            if (tx_ready && !tx_go) begin  // pr_data already holds pix[q]: the UART is far slower
                tx_go <= 1;
                tx_data <= pr_data[7:0];
                q <= q + 1'b1;
                if (q == NN - 1) st <= S_SYNC;
            end
            default: st <= S_SYNC;
        endcase
    end

    assign LED = {st == S_HDR || st == S_TX, frame_tog, st == S_RX};
endmodule
