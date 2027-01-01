# Build the Boolean Board bitstream and report size and speed.
#
#   vivado -mode batch -source fpga/build.tcl
#
# The slowest speed grade is assumed, so the result also works on faster chips.
# To use another part, add: -tclargs PART

set part [expr {[llength $argv] > 0 ? [lindex $argv 0] : "xc7s50csga324-1"}]

# memory files are found relative to the project folder
cd [file normalize [file join [file dirname [info script]] ..]]
set out fpga/out
file mkdir $out

if {[llength [get_parts -quiet $part]] == 0} {
    puts "ERROR: part $part is not installed. Installed XC7S50 parts: [get_parts -quiet xc7s50*]"
    exit 1
}

foreach f {tinylm_params tinylm_pkg memories arith mac_engine norm_unit softmax_mix tinylm uart sampler tinylm_uart} {
    read_verilog -sv rtl/$f.sv
}
read_verilog -sv fpga/boolean_top.sv
read_xdc fpga/boolean.xdc
synth_design -top boolean_top -part $part

# without its memory files the design still builds, but with the weights optimized away
set brams [llength [get_cells -quiet -hierarchical -filter {REF_NAME =~ RAMB*}]]
if {$brams < 20} {
    puts "ERROR: only $brams block RAMs. The weights in rtl/mem were probably not loaded; see the \$readmemh messages above."
    exit 1
}

opt_design
place_design
phys_opt_design
route_design

report_utilization -hierarchical -file $out/utilization_by_module.txt
report_utilization               -file $out/utilization.txt
report_timing_summary            -file $out/timing_summary.txt
report_timing -max_paths 20 -nworst 1 -file $out/slowest_paths.txt
write_checkpoint -force $out/tinylm.dcp

set path  [lindex [get_timing_paths -delay_type max] 0]
set slack [get_property SLACK $path]
set hold  [get_property SLACK [lindex [get_timing_paths -delay_type min] 0]]
set period [get_property REQUIREMENT $path]
puts "RESULT part=$part period=$period setup_slack=$slack hold_slack=$hold"
puts [format "RESULT fastest clock is about %.1f MHz" [expr {1000.0 / ($period - $slack)}]]
if {$slack < 0 || $hold < 0} {
    puts "RESULT timing NOT MET, so no bitstream was written. See $out/slowest_paths.txt"
    exit 1
}
write_bitstream -force $out/tinylm.bit
puts "RESULT timing MET. Bitstream: $out/tinylm.bit"
