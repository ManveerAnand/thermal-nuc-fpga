// Simulates one full VGA frame and rebuilds the picture the way a monitor does:
// position comes only from the HS/VS pulses. Writes sim_frame.txt (480 rows x 640 hex
// levels) for check_sim.py. Run from gen/ so $readmemh finds the .mem files.
//   +sw=0 / +sw=1 sets SW0 (default 1), +sw1=0 / +sw1=1 sets SW1 (default 0)
//   +fast  forces the pixel enable high: the NUC datapath then takes a new pixel every
//          100 MHz clock (not a valid VGA signal, but proves the pipeline's throughput)
// Also prints measured timing (frame period, latency, NUC pixels/frame), the on-board
// counters, and the text the 7-segment display shows.
`timescale 1ns / 1ps
module tb;
    reg clk = 0, sw = 1, sw1 = 0;
    always #5 clk = ~clk;  // 100 MHz

    wire [3:0] r, g, b;
    wire [6:0] seg;
    wire [7:0] an;
    wire hs, vs, led, led1, dp;
    nuc_vga_top dut (
        .CLK100MHZ(clk), .SW0(sw), .SW1(sw1), .LED0(led), .LED1(led1),
        .VGA_R(r), .VGA_G(g), .VGA_B(b), .VGA_HS(hs), .VGA_VS(vs),
        .SEG(seg), .DP(dp), .AN(an)
    );

    reg [3:0] img[0:480*640-1];
    reg hs_d = 1, vs_d = 1, dumped = 0;
    integer hc = 0, vc = 0, frames = 0, x, y, f, errors = 0, swv, d;

    initial if ($value$plusargs("sw=%d", swv)) sw = swv;
    initial if ($value$plusargs("sw1=%d", swv)) sw1 = swv;
    initial if ($test$plusargs("fast")) force dut.en = 1'b1;

    // timing probes (ns)
    real t_vs1 = 0, t_in = 0, t_out = 0, t_first = 0, t_last = 0, t_vs2 = 0;
    integer ticks = 0, npix = 0;

    always @(posedge clk)
        if (dut.en && !dumped) begin  // one sample per pixel
            // VS rises at the start of line 492; each HS rise is followed by the NEXT line's
            // pixels, so after the first HS rise we are in line 493 and visible line 0 is vc=32.
            if (!vs_d && vs) begin
                vc = -1;
                frames = frames + 1;
            end
            if (!hs_d && hs) begin  // HS rising: 48 back-porch pixels, then x = 0
                hc = 0;
                vc = vc + 1;
            end else hc = hc + 1;
            hs_d <= hs;
            vs_d <= vs;

            x = hc - 48;
            y = vc - 32;
            if (frames == 1) begin
                ticks = ticks + 1;
                if (t_vs1 == 0) t_vs1 = $realtime;
                // pixel (RX, PY) entering the pipeline (counters) and leaving it (VGA pins)
                if (t_in == 0 && dut.h == dut.RX && dut.v == dut.PY) t_in = $realtime;
                if (t_out == 0 && x == dut.RX && y == dut.PY) t_out = $realtime;
                if (x >= dut.RX && x < dut.RX + 256 && y >= dut.PY && y < dut.PY + 256) begin
                    if (npix == 0) t_first = $realtime;
                    t_last = $realtime;
                    npix = npix + 1;
                end
                if (x >= 0 && x < 640 && y >= 0 && y < 480) img[y*640+x] = r;
                else if (r | g | b) errors = errors + 1;  // colour during blanking upsets monitors
                if (r !== g || r !== b) errors = errors + 1;
            end
            if (frames == 2) begin
                t_vs2 = $realtime;
                f = $fopen("sim_frame.txt", "w");
                for (y = 0; y < 480; y = y + 1) begin
                    for (x = 0; x < 640; x = x + 1) $fwrite(f, "%h", img[y*640+x]);
                    $fwrite(f, "\n");
                end
                $fclose(f);
                dumped = 1;
            end
        end

    function [7:0] segchar(input [6:0] s);  // active-low {g..a} -> ASCII
        case (s)
            7'b1000000: segchar = "0"; 7'b1111001: segchar = "1"; 7'b0100100: segchar = "2";
            7'b0110000: segchar = "3"; 7'b0011001: segchar = "4"; 7'b0010010: segchar = "5";
            7'b0000010: segchar = "6"; 7'b1111000: segchar = "7"; 7'b0000000: segchar = "8";
            7'b0010000: segchar = "9"; 7'b0001110: segchar = "F"; 7'b0001100: segchar = "P";
            7'b1111111: segchar = " ";
            default:    segchar = "?";
        endcase
    endfunction

    reg [8*8-1:0] text;
    initial begin
        wait (dumped);
        repeat (100) @(posedge clk);  // counters latched on the VS edge, BCD needs 21 clocks
        $display("frame captured, SW0=%0d LED0=%0d SW1=%0d LED1=%0d, blanking/colour errors=%0d",
                 sw, led, sw1, led1, errors);
        $display("TIMING frame_period_ms=%0.4f fps=%0.2f pixel_ticks=%0d tick_ns=%0.1f",
                 (t_vs2 - t_vs1) / 1e6, 1e9 / (t_vs2 - t_vs1), ticks, (t_vs2 - t_vs1) / ticks);
        $display("TIMING latency_ns=%0.1f latency_ticks=%0.1f",
                 t_out - t_in, (t_out - t_in) / ((t_vs2 - t_vs1) / ticks));
        $display("TIMING nuc_pixels=%0d first_to_last_ms=%0.4f", npix, (t_last - t_first) / 1e6);
        $display("COUNTERS frame_us=%0d frame_pix=%0d", dut.frame_us, dut.frame_pix);
        for (d = 7; d >= 0; d = d - 1) begin  // step the display multiplexer through all digits
            force dut.refresh = d << 17;
            repeat (3) @(posedge clk);
            if (an !== ~(8'b1 << d)) errors = errors + 1;
            text[8*d+:8] = segchar(seg);
        end
        $display("7SEG \"%s\" (anode errors=%0d)", text, errors);
        $finish;
    end
endmodule
