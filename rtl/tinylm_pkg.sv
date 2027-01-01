// Fixed-point helpers. They match the functions of the same name in c/tinylm_int8.c.
package tinylm_pkg;
    // divide by 2**s, rounding to nearest (s >= 1)
    function automatic logic signed [63:0] round_shift(input logic signed [63:0] v,
                                                       input logic [5:0] s);
        round_shift = (v + $signed(64'd1 << (s - 6'd1))) >>> s;
    endfunction

    // limit to [-lim, lim]
    function automatic logic signed [63:0] clamp(input logic signed [63:0] v,
                                                 input logic signed [63:0] lim);
        clamp = (v > lim) ? lim : (v < -lim) ? -lim : v;
    endfunction
endpackage
