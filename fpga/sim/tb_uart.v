// Testbench for nuc_uart_top: plays the laptop. Streams uart_in.mem byte by byte over the UART
// pin, captures every byte the FPGA sends back and compares it with uart_expected.mem
// ("xx" = cycle-count byte, printed instead of compared). Run from the folder that holds
// params.vh, gain.mem, offset.mem and the two uart_*.mem files (made by make_uart_test.py).
`timescale 1ns / 1ps
module tb_uart;
    localparam CPB = 8;          // fast UART for simulation: 8 clocks per bit
    localparam NIN = 1026, NOUT = 1034;  // 2 frames of 16x16: 2*(1+512) in, 2*(5+512) out
    reg clk = 0;
    always #5 clk = ~clk;

    reg rx_line = 1;  // PC -> FPGA
    wire tx_line;     // FPGA -> PC
    wire [2:0] led;
    nuc_uart_top #(.CLKS_PER_BIT(CPB)) dut (
        .CLK100MHZ(clk), .UART_TXD_IN(rx_line), .UART_RXD_OUT(tx_line), .LED(led)
    );

    reg [7:0] tin[0:NIN-1];
    reg [7:0] texp[0:NOUT-1];
    integer i, b, nrx = 0, errors = 0, frame_start = 0;
    reg [31:0] cyc;

    task send_byte(input [7:0] v);
        begin
            rx_line = 0; repeat (CPB) @(posedge clk);
            for (b = 0; b < 8; b = b + 1) begin rx_line = v[b]; repeat (CPB) @(posedge clk); end
            rx_line = 1; repeat (CPB) @(posedge clk);
        end
    endtask

    // PC side: send frame 1, wait for its full answer, then frame 2 (as the real script will)
    initial begin
        $readmemh("uart_in.mem", tin);
        $readmemh("uart_expected.mem", texp);
        repeat (20) @(posedge clk);
        for (i = 0; i < NIN; i = i + 1) begin
            send_byte(tin[i]);
            if (i == NIN / 2 - 1) wait (nrx == NOUT / 2);
        end
        wait (nrx == NOUT);
        repeat (50) @(posedge clk);
        $display("UART TEST: %0d bytes back, %0d mismatches", nrx, errors);
        $finish;
    end

    // capture the FPGA's bytes, sampling in the middle of each bit
    reg [7:0] got;
    initial forever begin
        @(negedge tx_line);
        repeat (CPB / 2) @(posedge clk);
        for (b = 0; b < 8; b = b + 1) begin repeat (CPB) @(posedge clk); got[b] = tx_line; end
        repeat (CPB) @(posedge clk);
        if (!tx_line) errors = errors + 1;  // missing stop bit
        if (texp[nrx] === 8'hxx) begin
            cyc[8*((nrx - frame_start) - 1)+:8] = got;
            if (nrx - frame_start == 4) $display("frame done: NUC pass took %0d clocks", cyc);
        end else if (got !== texp[nrx]) begin
            if (errors < 5) $display("byte %0d: got %h expected %h", nrx, got, texp[nrx]);
            errors = errors + 1;
        end
        nrx = nrx + 1;
        if (nrx == NOUT / 2) frame_start = nrx;
    end

    initial begin
        #50_000_000;
        $display("TIMEOUT after %0d bytes", nrx);
        $finish;
    end
endmodule
