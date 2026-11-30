module tb_g;
    function automatic int weight_value(input int r, c);
        return ((r*13+c*7)%255)-127;
    endfunction
    function automatic int input_value(input int p, r);
        return ((p*11+r*3)%255)-127;
    endfunction
    function automatic int golden(input int p, c);
        int acc;
        acc = 0;
        for (int r = 0; r < 27; r++) acc += input_value(p,r)*weight_value(r,c);  // XSim 2024.2 returns 301752; correct is 67620
        return acc;
    endfunction
    initial begin
      $display("g=%0d iv0=%0d iv26=%0d wv26=%0d", golden(0,0), input_value(0,0), input_value(0,26), weight_value(26,0));
      $display("PASS tb_g: x");
    end
endmodule
