# Load a bitstream into the board over the USB "PROG" port:
#   vivado -mode batch -source program.tcl                                         (VGA demo, out/nuc_demo.bit)
#   vivado -mode batch -source program.tcl -tclargs out/nuc_uart_top/nuc_uart_top.bit   (streaming design)
# (Volatile: the design is lost at power-off; just run this again.)
set root [file dirname [file normalize [info script]]]
set bit  [expr {$argc ? [file normalize [file join $root [lindex $argv 0]]] : "$root/out/nuc_demo.bit"}]
open_hw_manager
connect_hw_server
open_hw_target
set dev [lindex [get_hw_devices xc7a*] 0]
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "### Programmed $dev with $bit"
close_hw_manager
