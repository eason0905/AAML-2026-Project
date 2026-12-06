# Final Project: wire the NPU's whole-cache flush handshake to the CPU in the MMIO block design.
# Run once from Platform/:  vivado -mode batch -source hw/update_bd_flush.tcl
set origin_dir [file normalize [file dirname [info script]]]
set hw_srcs "$origin_dir/srcs"
set work [file normalize "$origin_dir/../build/bd_update"]
file mkdir $work
create_project bd_update $work -part xc7a100tcsg324-1 -force
add_files -norecurse [glob -nocomplain "$hw_srcs/sources_1/imports/*.v" "$hw_srcs/sources_1/imports/*.sv"]
add_files -norecurse [glob -nocomplain "$hw_srcs/*.v"]
add_files -norecurse [file normalize "$hw_srcs/sources_1/bd/MMIO/MMIO.bd"]
set defs_file [file normalize "$hw_srcs/sources_1/riscv_defs.v"]
if {[file exists $defs_file]} {
    add_files -norecurse $defs_file
    set_property file_type "Verilog Header" [get_files $defs_file]
    set_property is_global_include true [get_files $defs_file]
}
update_compile_order -fileset sources_1
open_bd_design [get_files MMIO.bd]
update_module_reference [get_ips {MMIO_CPU_0_0 MMIO_NPU_0_0}]
foreach {npu_pin cpu_pin} {cache_flush_req npu_flush_req cache_flush_ack npu_flush_ack} {
    set existing [get_bd_nets -quiet -of_objects [get_bd_pins NPU_0/$npu_pin]]
    if {$existing eq ""} {
        connect_bd_net [get_bd_pins NPU_0/$npu_pin] [get_bd_pins CPU_0/$cpu_pin]
        puts ">> connected NPU_0/$npu_pin <-> CPU_0/$cpu_pin"
    }
}
validate_bd_design
save_bd_design
puts ">> MMIO.bd updated"
close_project
