// Replays tokens from a file and compares every logit with the value from the C model.
// Line format: first token error best logit0 ... logitN
`timescale 1ns/1ps
module tb_tinylm;
    import tinylm_params::*;
    parameter MEM_DIR = "rtl/mem";

    logic clk = 0, rst = 1;
    logic in_valid = 0, in_ready, in_first = 0, error, logit_valid, done;
    logic [6:0] in_token = 0, logit_index, best_token;
    logic signed [31:0] logit_value;
    always #5 clk = ~clk;

    tinylm #(.MEM_DIR(MEM_DIR)) dut (.*);

    int fd, tokens = 0, rejected = 0, bad = 0, checked = 0;
    int first, token, want_error, want_best, got;
    int cycles, max_cycles = 0;
    int want [0:VOCAB-1];
    string path;

    // !== also catches unknown (X) values
    always @(negedge clk) if (logit_valid) begin
        if (logit_index !== 7'(got) || logit_value !== want[got]) begin
            bad++;
            if (bad <= 5) $display("token %0d logit %0d: got [%0d] %0d, want %0d",
                                   tokens, got, logit_index, logit_value, want[got]);
        end
        got++;
        checked++;
    end

    initial begin
        if (!$value$plusargs("vectors=%s", path)) $fatal(1, "missing +vectors=FILE");
        fd = $fopen(path, "r");
        if (fd == 0) $fatal(1, "cannot open vectors");
        repeat (4) @(negedge clk);
        rst = 0;
        while ($fscanf(fd, "%d %d %d %d", first, token, want_error, want_best) == 4) begin
            for (int i = 0; i < VOCAB; i++) void'($fscanf(fd, "%d", want[i]));
            repeat ($urandom_range(3)) @(negedge clk);
            while (in_ready !== 1'b1) @(negedge clk);
            got = 0;
            in_valid = 1; in_first = first[0]; in_token = token[6:0];
            @(negedge clk);
            in_valid = 0; in_first = 1'($urandom); in_token = 7'($urandom);   // must be ignored
            cycles = 1;
            while (!(done === 1'b1 || error === 1'b1) && cycles < 100000) begin
                @(negedge clk);
                cycles++;
            end
            if (error !== want_error[0] || done !== !want_error[0]) begin
                bad++;
                $display("token %0d: done=%b error=%b, want error=%0d", tokens, done, error, want_error);
            end
            if (want_error != 0) begin
                rejected++;
                if (got != 0) bad++;
            end else begin
                if (got != VOCAB || best_token !== 7'(want_best)) begin
                    bad++;
                    $display("token %0d: %0d logits, best %0d, want %0d", tokens, got, best_token, want_best);
                end
                if (cycles > max_cycles) max_cycles = cycles;
            end
            tokens++;
        end
        $display("RESULT tokens=%0d rejected=%0d logits=%0d mismatches=%0d max_cycles=%0d",
                 tokens, rejected, checked, bad, max_cycles);
        $finish;
    end
endmodule
