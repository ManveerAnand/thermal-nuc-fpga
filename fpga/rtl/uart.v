// 8N1 UART receiver and transmitter, used by nuc_clahe_top.v.
// (nuc_uart_top.v keeps its own inline copy of the same logic: it is the bitstream measured on
// the board on 13 Nov 2026, so it was left unchanged.)
`timescale 1ns / 1ps

// One-clock 'valid' pulse with the received byte; samples each bit in its middle.
module uart_rx #(
    parameter CLKS_PER_BIT = 50
) (
    input  wire       clk,
    input  wire       rxd,
    output reg        valid = 0,
    output reg  [7:0] data  = 0
);
    reg [1:0] s = 2'b11;
    always @(posedge clk) s <= {s[0], rxd};  // synchroniser
    wire rx = s[1];
    reg [7:0] cnt = 0, sh = 0;
    reg [3:0] bitn = 0;
    reg busy = 0;
    always @(posedge clk) begin
        valid <= 0;
        if (!busy) begin
            if (!rx) begin  // start bit edge: wait half a bit to sample in the middle
                busy <= 1;
                cnt  <= CLKS_PER_BIT / 2;
                bitn <= 0;
            end
        end else if (cnt != 0) cnt <= cnt - 1'b1;
        else begin
            cnt  <= CLKS_PER_BIT - 1;
            bitn <= bitn + 1'b1;
            if (bitn == 0) begin
                if (rx) busy <= 0;  // glitch, not a start bit
            end else if (bitn <= 8) sh <= {rx, sh[7:1]};  // LSB first
            else begin  // stop bit
                busy <= 0;
                if (rx) begin
                    valid <= 1;
                    data  <= sh;
                end
            end
        end
    end
endmodule

// Starts sending 'data' on a clock where go = 1 and ready = 1.
module uart_tx #(
    parameter CLKS_PER_BIT = 50
) (
    input  wire       clk,
    input  wire       go,
    input  wire [7:0] data,
    output wire       ready,
    output wire       txd
);
    reg [9:0] sh = 10'h3FF;
    reg [3:0] left = 0;
    reg [7:0] cnt = 0;
    assign ready = (left == 0);
    assign txd = sh[0];
    always @(posedge clk)
        if (left == 0) begin
            if (go) begin
                sh   <= {1'b1, data, 1'b0};
                left <= 10;
                cnt  <= CLKS_PER_BIT - 1;
            end
        end else if (cnt != 0) cnt <= cnt - 1'b1;
        else begin
            sh   <= {1'b1, sh[9:1]};
            left <= left - 1'b1;
            cnt  <= CLKS_PER_BIT - 1;
        end
endmodule
