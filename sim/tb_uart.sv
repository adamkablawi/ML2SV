// Types a script into tinylm_uart over the serial line and records the reply.
// Script lines: 0-255 send that byte, 256 wait for the "> " prompt,
// 1000+n wait until n bytes have arrived since the last prompt.
`timescale 1ns/1ps
module tb_uart;
    parameter MEM_DIR = "rtl/mem";
    parameter int GEN_CHARS = 90;
    parameter int CLKS_PER_BIT = 434;

    logic clk = 0, rst = 1, rxd = 1, txd, busy;
    logic [3:0] temperature;
    logic [6:0] last_char;
    always #10 clk = ~clk;
    tinylm_uart #(.MEM_DIR(MEM_DIR), .GEN_CHARS(GEN_CHARS), .CLKS_PER_BIT(CLKS_PER_BIT)) dut (.*);

    int in_fd, op, sw, received = 0, prompts = 0, seen = 0;
    logic [7:0] rx_shift, previous = 0;
    string path;

    // independent receiver
    always begin
        @(negedge txd);
        repeat (CLKS_PER_BIT / 2) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            repeat (CLKS_PER_BIT) @(posedge clk);
            rx_shift = {txd, rx_shift[7:1]};
        end
        repeat (CLKS_PER_BIT) @(posedge clk);
        if (txd !== 1'b1) $display("FRAMING ERROR");
        $display("BYTE %0d", rx_shift);
        received++;
        if (previous == ">" && rx_shift == " ") begin
            prompts++;
            received = 0;
        end
        previous = rx_shift;
    end
    logic start_q = 0;
    always @(negedge clk) begin
        if (start_q) $display("SEED %0d", dut.u_sampler.state);
        start_q = dut.start;
    end

    task automatic send(input logic [7:0] b);
        logic [9:0] frame = {1'b1, b, 1'b0};
        for (int i = 0; i < 10; i++) begin
            rxd = frame[i];
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    initial begin
        if (!$value$plusargs("script=%s", path)) $fatal(1, "missing +script=FILE");
        if (!$value$plusargs("sw=%d", sw)) sw = 0;
        temperature = sw[3:0];
        in_fd = $fopen(path, "r");
        repeat (5) @(negedge clk);
        rst = 0;
        while ($fscanf(in_fd, "%d", op) == 1) begin
            if (op < 256) send(op[7:0]);
            else if (op == 256) begin
                wait (prompts > seen);
                seen++;
            end else wait (received >= op - 1000);
        end
        $display("FINISHED cycles=%0d", $time / 20);
        $finish;
    end
endmodule
