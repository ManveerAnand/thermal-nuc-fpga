// Testbench for nuc_clahe_top: plays the laptop. Streams uart_in.mem over the UART pin, captures
// every byte sent back and compares it with uart_expected.mem ("xx" = clock-count byte, printed).
// Run from a folder made by make_clahe_test.py (params.vh, gain.mem, offset.mem, tb_params.vh, ...).
`timescale 1ns / 1ps
module tb_clahe;
    localparam CPB = 8;  // fast UART for simulation: 8 clocks per bit
`include "tb_params.vh"  // NIN, NOUT: 2 frames
    reg clk = 0;
    always #5 clk = ~clk;

    reg rx_line = 1;
    wire tx_line;
    wire [2:0] led;
    nuc_clahe_top #(.CLKS_PER_BIT(CPB)) dut (
        .CLK100MHZ(clk), .UART_TXD_IN(rx_line), .UART_RXD_OUT(tx_line), .LED(led)
    );

    reg [7:0] tin[0:NIN-1];
    reg [7:0] texp[0:NOUT-1];
    integer i, b, nrx = 0, errors = 0, frame_start = 0;
    reg [95:0] cyc;

    task send_byte(input [7:0] v);
        begin
            rx_line = 0; repeat (CPB) @(posedge clk);
            for (b = 0; b < 8; b = b + 1) begin rx_line = v[b]; repeat (CPB) @(posedge clk); end
            rx_line = 1; repeat (CPB) @(posedge clk);
        end
    endtask

    initial begin
        $readmemh("uart_in.mem", tin);
        $readmemh("uart_expected.mem", texp);
        repeat (20) @(posedge clk);
        for (i = 0; i < NIN; i = i + 1) begin
            send_byte(tin[i]);
            if (i == NIN / 2 - 1) wait (nrx == NOUT / 2);  // like the laptop: wait for the answer
        end
        wait (nrx == NOUT);
        repeat (50) @(posedge clk);
        $display("CLAHE TEST: %0d bytes back, %0d mismatches", nrx, errors);
        $finish;
    end

    reg [7:0] got;
    initial forever begin
        @(negedge tx_line);
        repeat (CPB / 2) @(posedge clk);
        for (b = 0; b < 8; b = b + 1) begin repeat (CPB) @(posedge clk); got[b] = tx_line; end
        repeat (CPB) @(posedge clk);
        if (!tx_line) errors = errors + 1;
        if (texp[nrx] === 8'hxx) begin
            cyc[8*((nrx - frame_start) - 1)+:8] = got;
            if (nrx - frame_start == 12)
                $display("frame done: pass1 %0d, pass2 %0d, pass3 %0d clocks, total %0d",
                         cyc[31:0], cyc[63:32], cyc[95:64], cyc[31:0] + cyc[63:32] + cyc[95:64]);
        end else if (got !== texp[nrx]) begin
            if (errors < 8) $display("byte %0d (pixel %0d of its frame): got %0d expected %0d",
                                     nrx, nrx - frame_start - 13, got, texp[nrx]);
            errors = errors + 1;
        end
        nrx = nrx + 1;
        if (nrx == NOUT / 2) frame_start = nrx;
    end

    initial begin
        #((NIN + NOUT) * CPB * 10 * 10 * 2 + 20_000_000);
        $display("TIMEOUT after %0d bytes", nrx);
        $finish;
    end
endmodule
