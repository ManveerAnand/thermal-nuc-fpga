# Build the bitstream (no GUI project needed):
#   vivado -mode batch -source build.tcl                               (VGA demo, Nexys A7-100T, gen/)
#   vivado -mode batch -source build.tcl -tclargs gen_50t              (VGA demo, Nexys A7-50T)
#   vivado -mode batch -source build.tcl -tclargs gen nuc_uart_top     (v3: frames over USB-UART)
#   vivado -mode batch -source build.tcl -tclargs gen nuc_clahe_top    (NUC + CLAHE over USB-UART)
# Output: VGA demo -> out/nuc_demo.bit; other designs -> out/<top>/<top>.bit (+ utilization, timing)
set root [file dirname [file normalize [info script]]]
set gen  $root/[expr {$argc > 0 ? [lindex $argv 0] : "gen"}]
set top  [expr {$argc > 1 ? [lindex $argv 1] : "nuc_vga_top"}]
set vga  [expr {$top eq "nuc_vga_top"}]
set out  [expr {$vga ? "$root/out" : "$root/out/$top"}]
set bit  [expr {$vga ? "nuc_demo.bit" : "$top.bit"}]
set xdc  [expr {$vga ? "nexys_a7.xdc" : "nuc_uart_top.xdc"}]  ;# both UART designs use the same pins
file mkdir $out

set fh [open $gen/part.txt]; set part [string trim [read $fh]]; close $fh
puts "### Building for $part"

# Vivado writes scratch files into the current folder, and gen/ once lost its .mem files after a
# build run from there. So build in out/.../work from copies; the RTL's $readmemh uses bare names.
set work $out/work
file mkdir $work
foreach f [glob -directory $gen *.mem] { file copy -force $f $work }
cd $work
# [list ...]: these commands split a plain string on spaces, which breaks paths like "D:/Dev 2.0"
read_verilog [glob -directory $root/rtl *.v]  ;# synthesis elaborates only what $top uses
read_xdc     [list $root/constraints/$xdc]
read_mem     [glob -directory $work *.mem]

synth_design -top $top -part $part -include_dirs [list $gen]
opt_design
place_design
route_design

report_utilization    -file $out/utilization.txt
report_timing_summary -file $out/timing.txt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
if {$wns < 0} { puts "### WARNING: timing NOT met (WNS = $wns ns), see out/timing.txt" }

write_bitstream -force $out/$bit
puts "### DONE: $out/$bit  (WNS = $wns ns)"
