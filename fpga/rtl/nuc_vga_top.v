// NUC demo for the Digilent Nexys A7.
// A stored 16-bit thermal frame is drawn twice on a VGA monitor (640x480 @ 60 Hz):
//   left pane  = raw sensor frame
//   right pane = raw * gain + offset (per-pixel two-point NUC) while SW0 is on,
//                raw again while SW0 is off. LED0 shows SW0.
// The 7-segment display shows on-board measurements (LED1 shows SW1):
//   SW1 down: "F" + frame period in microseconds, timed between VGA_VS pulses at the pin
//   SW1 up:   "P" + pixels that left the pipeline NUC-corrected during the last frame
// raw/gain/offset and the display windows come from python/export_mem.py (gen/).
`timescale 1ns / 1ps
module nuc_vga_top (
    input  wire       CLK100MHZ,
    input  wire       SW0,
    input  wire       SW1,
    output wire       LED0,
    output wire       LED1,
    output reg  [3:0] VGA_R  = 0,
    output reg  [3:0] VGA_G  = 0,
    output reg  [3:0] VGA_B  = 0,
    output reg        VGA_HS = 1,
    output reg        VGA_VS = 1,
    output reg  [6:0] SEG    = 7'h7F,  // {CG..CA}, active low
    output wire       DP,
    output reg  [7:0] AN     = 8'hFF   // AN[0] = rightmost digit, active low
);
`include "params.vh"  // IMG_BITS, RAW_LO, RAW_MUL, COR_LO, COR_MUL

    localparam N = 1 << IMG_BITS;  // image is N x N
    localparam SH = 8 - IMG_BITS;  // panes are 256x256 screen pixels; a 128 image is shown 2x
    localparam GAIN_FRAC = 15;  // gain is unsigned Q2.15 in an 18-bit word
    localparam LX = 32, RX = 352, PY = 112;  // pane origins

    wire clk = CLK100MHZ;

    // SW0 is asynchronous to clk: two-flop synchroniser
    reg [1:0] sw_s = 0;
    always @(posedge clk) sw_s <= {sw_s[0], SW0};
    assign LED0 = sw_s[1];

    // 25 MHz pixel enable (25.0 vs the 25.175 MHz spec: accepted by monitors)
    reg [1:0] div = 0;
    reg en = 0;
    always @(posedge clk) begin
        div <= div + 1'b1;
        en  <= (div == 2'd3);
    end

    // 640x480@60: H 640+16+96+48 = 800, V 480+10+2+33 = 525, both syncs active low
    reg [9:0] h = 0, v = 0;
    always @(posedge clk)
        if (en) begin
            if (h == 799) begin
                h <= 0;
                v <= (v == 524) ? 10'd0 : v + 1'b1;
            end else h <= h + 1'b1;
        end

    // Pipeline: every stage advances once per pixel (en). Stage k holds pixel (now - k).
    // tag = {hsync, vsync, inside a pane, show corrected}; carried alongside the data.
    // Stage 1: pane hit test and memory address
    wire in_l = h >= LX && h < LX + 256 && v >= PY && v < PY + 256;
    wire in_r = h >= RX && h < RX + 256 && v >= PY && v < PY + 256;
    wire [9:0] px = in_r ? h - RX : h - LX;
    wire [9:0] py = v - PY;
    reg [2*IMG_BITS-1:0] addr1 = 0;  // the initial value keeps it out of the ROMs (see nuc_uart_top.v, p)
    reg [3:0] tag1 = 4'b1100;
    always @(posedge clk)
        if (en) begin
            addr1 <= {py[7:SH], px[7:SH]};
            tag1  <= {~(h >= 656 && h < 752), ~(v >= 490 && v < 492), in_l | in_r, in_r & sw_s[1]};
        end

    // tags for stages 2..6; stage k lives at tsr[4*(k-2) +: 4]
    reg [19:0] tsr = {5{4'b1100}};
    always @(posedge clk) if (en) tsr <= {tsr[15:0], tag1};
    wire [3:0] t4 = tsr[8+:4];
    wire [3:0] t6 = tsr[16+:4];

    // Stage 2: block-RAM reads
    (* rom_style = "block" *) reg [15:0] raw_mem [0:N*N-1];
    (* rom_style = "block" *) reg [17:0] gain_mem[0:N*N-1];
    (* rom_style = "block" *) reg [17:0] off_mem [0:N*N-1];
    initial begin
        $readmemh("raw.mem", raw_mem);
        $readmemh("gain.mem", gain_mem);
        $readmemh("offset.mem", off_mem);
    end
    reg [15:0] raw2;
    reg [17:0] gain2, off2;
    always @(posedge clk)
        if (en) begin
            raw2  <= raw_mem[addr1];
            gain2 <= gain_mem[addr1];
            off2  <= off_mem[addr1];
        end

    // Stage 3: raw * gain (17x18 signed, one DSP48)
    reg signed [34:0] prod3;
    reg [15:0] raw3;
    reg signed [17:0] off3;
    always @(posedge clk)
        if (en) begin
            prod3 <= $signed({1'b0, raw2}) * $signed(gain2);
            raw3  <= raw2;
            off3  <= off2;
        end

    // Stage 4: + offset  -> corrected pixel
    reg signed [20:0] cor4;
    reg [15:0] raw4;
    always @(posedge clk)
        if (en) begin
            cor4 <= (prod3 >>> GAIN_FRAC) + off3;
            raw4 <= raw3;
        end

    // Stage 5: pick raw or corrected and its display window
    reg signed [21:0] diff5;
    reg signed [17:0] mul5;
    always @(posedge clk)
        if (en) begin
            if (t4[0]) begin
                diff5 <= cor4 - COR_LO;
                mul5  <= COR_MUL;
            end else begin
                diff5 <= $signed({1'b0, raw4}) - RAW_LO;
                mul5  <= RAW_MUL;
            end
        end

    // Stage 6: scale into 16 grey levels (fixed point, >> 16 below)
    reg signed [39:0] sc6;
    always @(posedge clk) if (en) sc6 <= diff5 * mul5;

    // Stage 7: clamp to 0..15 and drive the VGA pins (black outside the panes)
    wire signed [23:0] lvl = sc6 >>> 16;
    wire [3:0] grey = (lvl < 0) ? 4'd0 : (lvl > 15) ? 4'd15 : lvl[3:0];
    always @(posedge clk)
        if (en) begin
            VGA_R  <= t6[1] ? grey : 4'd0;
            VGA_G  <= t6[1] ? grey : 4'd0;
            VGA_B  <= t6[1] ? grey : 4'd0;
            VGA_HS <= t6[3];
            VGA_VS <= t6[2];
        end

    // ---------------- On-board measurement ----------------
    reg [1:0] sw1_s = 0;
    always @(posedge clk) sw1_s <= {sw1_s[0], SW1};
    assign LED1 = sw1_s[1];

    // Frame period: 100 MHz clocks between rising edges of the VGA_VS pin, in whole microseconds.
    // Corrected pixels: pixels whose stage-4 result was selected for output (right pane, SW0 up).
    reg vs_q = 1;
    reg [6:0] us_pre = 0;
    reg [19:0] us_cnt = 0, pix_cnt = 0, frame_us = 0, frame_pix = 0;
    always @(posedge clk) begin
        vs_q <= VGA_VS;
        if (VGA_VS && !vs_q) begin  // new frame: latch last frame's numbers
            frame_us  <= us_cnt;
            frame_pix <= pix_cnt;
            us_cnt    <= 0;
            us_pre    <= 1;  // this clock is the first of the new frame
            pix_cnt   <= 0;
        end else begin
            us_pre <= (us_pre == 99) ? 7'd0 : us_pre + 1'b1;
            if (us_pre == 99) us_cnt <= us_cnt + 1'b1;
            if (en && t4[0]) pix_cnt <= pix_cnt + 1'b1;
        end
    end

    // Binary -> 6 BCD digits, double dabble, one bit per clock (restarts every 21 clocks).
    // shortcut: 6 digits, values >= 1,000,000 would show wrong; frame time and pixel count stay far below.
    wire [19:0] shown = sw1_s[1] ? frame_pix : frame_us;
    reg [19:0] bin = 0;
    reg [23:0] bcd = 0, bcd_out = 0;
    reg [4:0] bit_n = 0;
    function [23:0] add3(input [23:0] b);
        integer i;
        begin
            add3 = b;
            for (i = 0; i < 6; i = i + 1) if (b[4*i+:4] > 4) add3[4*i+:4] = b[4*i+:4] + 4'd3;
        end
    endfunction
    always @(posedge clk)
        if (bit_n == 0) begin
            bcd_out <= bcd;
            bin <= shown;
            bcd <= 0;
            bit_n <= 20;
        end else begin
            {bcd, bin} <= {add3(bcd), bin} << 1;
            bit_n <= bit_n - 1'b1;
        end

    // 8-digit multiplex, ~95 Hz per digit. Digit 7 = mode letter, 6 = blank, 5..0 = value.
    reg [19:0] refresh = 0;
    always @(posedge clk) refresh <= refresh + 1'b1;
    wire [2:0] dig = refresh[19:17];
    wire [23:0] upper = bcd_out >> (4 * dig);
    wire [3:0] nib = upper[3:0];
    reg [6:0] seg;
    always @* begin
        case (nib)  // active low {g,f,e,d,c,b,a}
            4'd0: seg = 7'b1000000;
            4'd1: seg = 7'b1111001;
            4'd2: seg = 7'b0100100;
            4'd3: seg = 7'b0110000;
            4'd4: seg = 7'b0011001;
            4'd5: seg = 7'b0010010;
            4'd6: seg = 7'b0000010;
            4'd7: seg = 7'b1111000;
            4'd8: seg = 7'b0000000;
            default: seg = 7'b0010000;  // 9
        endcase
        if (dig == 7) seg = sw1_s[1] ? 7'b0001100 : 7'b0001110;  // "P" / "F"
        else if (dig == 6 || (dig != 0 && upper == 0)) seg = 7'b1111111;  // blank, incl. leading zeros
    end
    always @(posedge clk) begin
        SEG <= seg;
        AN  <= ~(8'b1 << dig);
    end
    assign DP = 1'b1;
endmodule
