#map = affine_map<()[s0] -> (s0 + 1)>
#map1 = affine_map<()[s0] -> (s0 + 16384)>
#map2 = affine_map<()[s0] -> (s0 + 2)>
#map3 = affine_map<()[s0] -> (s0 + 3)>
#map4 = affine_map<()[s0] -> (s0 + 32768)>
#map5 = affine_map<()[s0] -> (s0 + 49152)>
#map6 = affine_map<()[s0] -> (s0 - 1)>
#map7 = affine_map<()[s0, s1] -> (s0 + s1)>
#map8 = affine_map<()[s0, s1] -> (s0 + s1 + 16384)>
#map9 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128)>
#map10 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128)>
#map11 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128 + 16384)>
#map12 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128 + 16384)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hacc.hivmc_compatible_print = true, hacc.hivmc_version = #hacc.hivmc_version<"0.2.0">, hivm.disable_auto_tile_and_bind_subblock, hivm.module_core_type = #hivm.module_core_type<MIX>, memref.memref_as_ptr} {
  func.func @token_prefill_carried_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg11: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg12: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg13: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg14: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg15: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false]> : vector<20xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
    %qk_layout_ctrl = func.call @flagos_qk_enter_n_first() : () -> i64
    %qk_unit_flag = arith.constant 3 : i8
    %qk_page_even = arith.constant 6 : i64
    %qk_page_odd = arith.constant 7 : i64
    %kdeq_scratch_0 = arith.constant 376832 : i64
    %kdeq_scratch_1 = arith.constant 377856 : i64
    %kdeq_scratch_2 = arith.constant 378880 : i64
    %kdeq_scratch_3 = arith.constant 379904 : i64
    %kdeq_scratch_4 = arith.constant 380928 : i64
    %kdeq_scratch_5 = arith.constant 381952 : i64
    %kdeq_64 = arith.constant 64 : index
    %c0_i8 = arith.constant 0 : i8
    %c-1_i64 = arith.constant -1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c311296_i64 = arith.constant 311296 : i64
    %c245760_i64 = arith.constant 245760 : i64
    %c229376_i64 = arith.constant 229376 : i64
    %c212992_i64 = arith.constant 212992 : i64
    %c147456_i64 = arith.constant 147456 : i64
    %c81920_i64 = arith.constant 81920 : i64
    %c49152_i64 = arith.constant 49152 : i64
    %c32768_i64 = arith.constant 32768 : i64
    %c1_i32 = arith.constant 1 : i32
    %false = arith.constant false
    %true = arith.constant true
    %c256 = arith.constant 256 : index
    %c128 = arith.constant 128 : index
    %c0 = arith.constant 0 : index
    %c8192_i32 = arith.constant 8192 : i32
    %c11_i64 = arith.constant 11 : i64
    %c8_i64 = arith.constant 8 : i64
    %c5_i64 = arith.constant 5 : i64
    %c4_i64 = arith.constant 4 : i64
    %c4194304_i32 = arith.constant 4194304 : i32
    %c8_i32 = arith.constant 8 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c32768_i32 = arith.constant 32768 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c65536_i64 = arith.constant 65536 : i64
    %c16384_i64 = arith.constant 16384 : i64
    hivm.hir.set_ffts_base_addr %arg0
    %prefill_pv_ready = arith.constant 9 : i64
    hivm.hir.set_mask_norm
    hivm.hir.set_mask_norm
    %packed_page_mask = arith.constant 16383 : i32
    %packed_right_shift = arith.constant 14 : i32
    %packed_second_pair = arith.constant 1 : index
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.divsi %1, %arg19 : i32
    %gw64 = arith.constant 64 : i32
    %gh7 = arith.constant 7 : i32
    %gw_match = arith.cmpi eq, %arg17, %gw64 : i32
    %gh_match = arith.cmpi eq, %arg18, %gh7 : i32
    %gxy_match = arith.andi %gw_match, %gh_match : i1
    %gz_match = arith.cmpi eq, %arg19, %c1_i32 : i32
    %go_match = arith.cmpi eq, %arg16, %c0_i32 : i32
    %gxyo = arith.andi %gxy_match, %go_match : i1
    %g_compact = arith.andi %gxyo, %gz_match : i1
    %g_width = arith.select %g_compact, %c128_i32, %arg17 : i32
    %kr_four = arith.constant 4 : i32
    %kr_n = arith.constant 192 : i32
    %kr_skip = arith.constant 576 : i32
    %kr_end = arith.constant 448 : i32
    %kr_grid = arith.cmpi eq, %g_width, %c128_i32 : i32
    %kr_unit = arith.cmpi eq, %arg19, %c1_i32 : i32
    %kr_origin = arith.cmpi eq, %arg16, %c0_i32 : i32
    %kr_shape = arith.andi %kr_grid, %kr_unit : i1
    %kr_enabled = arith.andi %kr_shape, %kr_origin : i1
    %kr_in = arith.cmpi ult, %2, %kr_n : i32
    %kr_group = arith.andi %kr_enabled, %kr_in : i1
    %kr_out = arith.cmpi uge, %2, %kr_end : i32
    %kr_empty = arith.andi %kr_enabled, %kr_out : i1
    %kr_lanes = arith.select %kr_group, %kr_four, %c1_i32 : i32
    %kr_count = arith.select %kr_empty, %c0_i32, %kr_lanes : i32
    %kr_first = arith.muli %2, %kr_four : i32
    %kr_tail = arith.addi %2, %kr_skip : i32
    %kr_begin = arith.select %kr_in, %kr_first, %kr_tail : i32
    %kr_base = arith.select %kr_enabled, %kr_begin, %2 : i32
    scf.for %kr_lane = %c0_i32 to %kr_count step %c1_i32 : i32 {
      %kr_id = arith.addi %kr_base, %kr_lane : i32
      %kr_fill = arith.cmpi eq, %kr_lane, %c0_i32 : i32
    %dispatch_groups_per_kv = arith.constant 4 : i32
    %dispatch_tasks_per_kv = arith.muli %g_width, %dispatch_groups_per_kv : i32
    %dispatch_kv = arith.divsi %kr_id, %dispatch_tasks_per_kv : i32
    %dispatch_inside_kv = arith.remsi %kr_id, %dispatch_tasks_per_kv : i32
    %dispatch_head_first = arith.muli %dispatch_kv, %dispatch_groups_per_kv : i32
    %dispatch_head_lane = arith.remsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %3 = arith.addi %dispatch_head_first, %dispatch_head_lane : i32
    %dispatch_forward = arith.divsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %dispatch_last = arith.subi %g_width, %c1_i32 : i32
    %dispatch_reverse = arith.subi %dispatch_last, %dispatch_forward : i32
    %dispatch_second = arith.cmpi ne, %dispatch_kv, %c0_i32 : i32
    %zw_tail_len = arith.constant 96 : i32
    %zw_columns = arith.constant 6 : i32
    %zw_rows = arith.constant 16 : i32
    %zw_full = arith.cmpi sge, %g_width, %zw_tail_len : i32
    %zw_tail = arith.cmpi slt, %dispatch_reverse, %zw_tail_len : i32
    %zw_permute = arith.andi %zw_full, %zw_tail : i1
    %zw_column = arith.remui %dispatch_reverse, %zw_columns : i32
    %zw_row = arith.divui %dispatch_reverse, %zw_columns : i32
    %zw_base = arith.muli %zw_column, %zw_rows : i32
    %zw_tile = arith.addi %zw_base, %zw_row : i32
    %zw_second_tile = arith.select %zw_permute, %zw_tile, %dispatch_reverse : i32
    %6 = arith.select %dispatch_second, %zw_second_tile, %dispatch_forward : i32
    %7 = arith.addi %arg16, %6 : i32
    %8 = arith.divsi %3, %c8_i32 : i32
    %9 = arith.remsi %3, %c8_i32 : i32
    %10 = arith.muli %9, %c2_i32 : i32
    %11 = arith.divsi %10, %c8_i32 : i32
    %12 = arith.muli %3, %c128_i32 : i32
    %13 = arith.addi %12, %7 : i32
    %14 = arith.extsi %13 : i32 to i64
    %15 = arith.muli %3, %g_width : i32
    %16 = arith.addi %15, %6 : i32
    %17 = arith.extsi %16 : i32 to i64
    %18 = arith.index_cast %8 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg10 to offset: [%18], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %19 = memref.load %reinterpret_cast[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %20 = affine.apply #map()[%18]
    %reinterpret_cast_0 = memref.reinterpret_cast %arg10 to offset: [%20], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %21 = memref.load %reinterpret_cast_0[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %22 = arith.subi %21, %19 : i32
    %23 = arith.cmpi sge, %19, %c0_i32 : i32
    %24 = arith.cmpi sle, %21, %c8192_i32 : i32
    %25 = arith.andi %23, %24 : i1
    %26 = arith.cmpi sgt, %22, %c0_i32 : i32
    %27 = arith.andi %25, %26 : i1
    %28 = arith.cmpi sle, %22, %c8192_i32 : i32
    %29 = arith.andi %27, %28 : i1
    %30 = arith.select %29, %22, %c0_i32 : i32
    %31 = arith.muli %7, %c64_i32 : i32
    %reinterpret_cast_1 = memref.reinterpret_cast %arg9 to offset: [%18], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %32 = memref.load %reinterpret_cast_1[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %33 = arith.maxsi %32, %c0_i32 : i32
    %34 = arith.minsi %33, %c32768_i32 : i32
    %35 = arith.subi %34, %30 : i32
    %36 = arith.addi %31, %c64_i32 : i32
    %37 = arith.cmpi sle, %36, %30 : i32
    %38 = arith.cmpi sge, %35, %c0_i32 : i32
    %39 = arith.andi %37, %38 : i1
    %40 = arith.addi %35, %31 : i32
    %41 = arith.addi %40, %c256_i32 : i32
    %42 = arith.divsi %41, %c256_i32 : i32
    %43 = arith.select %39, %42, %c0_i32 : i32
    %44 = arith.muli %8, %c256_i32 : i32
    %45 = arith.index_cast %44 : i32 to index
    %46 = arith.muli %17, %c65536_i64 : i64
    %47 = arith.index_cast %46 : i64 to index
    %48 = arith.muli %8, %c2_i32 : i32
    %49 = arith.addi %48, %11 : i32
    %50 = arith.muli %49, %c4194304_i32 : i32
    %51 = arith.index_cast %50 : i32 to index
    %52 = arith.cmpi sgt, %43, %c0_i32 : i32
    scf.if %52 {
      %53 = arith.muli %14, %c16384_i64 : i64
      %54 = arith.index_cast %53 : i64 to index
      %query_heads = arith.constant 16 : i32
      %query_first = arith.addi %19, %31 : i32
      %query_row0 = arith.muli %query_first, %query_heads : i32
      %query_row = arith.addi %query_row0, %10 : i32
      %query_byte = arith.muli %query_row, %c128_i32 : i32
      %raw_query_index = arith.index_cast %query_byte : i32 to index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%raw_query_index], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %55 = hivm.hir.pointer_cast(%c0_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
      %cast = memref.cast %reinterpret_cast_2 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      %cast_3 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      func.call @flagos_load_query_heads(%cast, %cast_3) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      %packed_first_descriptor = memref.reinterpret_cast %arg8 to offset: [%c0], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %packed_first_word = memref.load %packed_first_descriptor[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %60 = arith.andi %packed_first_word, %packed_page_mask : i32
      %packed_first_shifted = arith.shrui %packed_first_word, %packed_right_shift : i32
      %66 = arith.andi %packed_first_shifted, %packed_page_mask : i32
      %67 = arith.extsi %60 : i32 to i64
      %68 = arith.muli %67, %c2_i64 : i64
      %69 = arith.extsi %11 : i32 to i64
      %70 = arith.addi %68, %69 : i64
      %71 = arith.muli %70, %c16384_i64 : i64
      %72 = arith.index_cast %71 : i64 to index
      %c8_head_bytes = arith.constant 65536 : index
      %c8_page_bytes = arith.constant 131072 : index
      %c8_tile_bytes = arith.constant 4096 : index
      %c8_pair_bytes = arith.constant 8192 : index
      %c8_three_tiles = arith.constant 12288 : index
      %c8_two = arith.constant 2 : index
      %c8_head = arith.index_cast %11 : i32 to index
      %c8_first = arith.muli %c8_head, %c8_head_bytes : index
      %c8_key_offset_0 = arith.addi %c8_first, %c0 : index
      %reinterpret_cast_6 = memref.reinterpret_cast %arg4 to offset: [%c8_key_offset_0], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %73 = hivm.hir.pointer_cast(%c16384_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
      %cast_7 = memref.cast %reinterpret_cast_6 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      %cast_8 = memref.cast %73 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      scf.if %kr_fill {
        func.call @flagos_load_shared_c8_key(%cast_7, %cast_8) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
      }
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID1>]
      %reinterpret_cast_9 = memref.reinterpret_cast %arg11 to offset: [%47], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %74 = hivm.hir.pointer_cast(%c0_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
      %cast_10 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_11 = memref.cast %73 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_12 = memref.cast %74 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      func.call @mma_tile_int8_t_to_int32_t_tb(%cast_10, %cast_11, %true, %c128, %c128, %c128, %cast_12, %c0_i64, %c1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
      %cast_13 = memref.cast %74 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      %cast_14 = memref.cast %reinterpret_cast_9 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      func.call @flagos_qk_shared_scalar_s8(%cast_13, %cast_14, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_0) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even ffts_base_addr = %arg0
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %75 = arith.extsi %66 : i32 to i64
      %76 = arith.muli %75, %c2_i64 : i64
      %77 = arith.addi %76, %69 : i64
      %78 = arith.muli %77, %c16384_i64 : i64
      %79 = arith.index_cast %78 : i64 to index
      %c8_key_offset_1 = arith.addi %c8_first, %c8_tile_bytes : index
      %reinterpret_cast_15 = memref.reinterpret_cast %arg4 to offset: [%c8_key_offset_1], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %80 = hivm.hir.pointer_cast(%c32768_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
      %cast_16 = memref.cast %reinterpret_cast_15 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      %cast_17 = memref.cast %80 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      scf.if %kr_fill {
        func.call @flagos_load_shared_c8_key(%cast_16, %cast_17) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
      }
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      %81 = affine.apply #map1()[%47]
      %reinterpret_cast_18 = memref.reinterpret_cast %arg11 to offset: [%81], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %82 = hivm.hir.pointer_cast(%c0_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %cast_19 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_20 = memref.cast %80 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_21 = memref.cast %82 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      func.call @mma_tile_int8_t_to_int32_t_tb(%cast_19, %cast_20, %true, %c128, %c128, %c128, %cast_21, %c-1_i64, %c0_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
      %cast_22 = memref.cast %82 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      %cast_23 = memref.cast %reinterpret_cast_18 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      func.call @flagos_qk_shared_scalar_s8(%cast_22, %cast_23, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_1) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64 ffts_base_addr = %arg0
      %83 = arith.cmpi sgt, %43, %c1_i32 : i32
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %v_second = scf.if %83 -> (i32) {
        %packed_second_descriptor = memref.reinterpret_cast %arg8 to offset: [%packed_second_pair], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_second_word = memref.load %packed_second_descriptor[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %92 = arith.andi %packed_second_word, %packed_page_mask : i32
        %packed_second_shifted = arith.shrui %packed_second_word, %packed_right_shift : i32
        %98 = arith.andi %packed_second_shifted, %packed_page_mask : i32
        %99 = affine.apply #map4()[%47]
        %100 = arith.extsi %92 : i32 to i64
        %101 = arith.muli %100, %c2_i64 : i64
        %102 = arith.addi %101, %69 : i64
        %103 = arith.muli %102, %c16384_i64 : i64
        %104 = arith.index_cast %103 : i64 to index
        %c8_key_offset_2 = arith.addi %c8_first, %c8_pair_bytes : index
        %reinterpret_cast_38 = memref.reinterpret_cast %arg4 to offset: [%c8_key_offset_2], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %105 = hivm.hir.pointer_cast(%c49152_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
        %cast_39 = memref.cast %reinterpret_cast_38 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %cast_40 = memref.cast %105 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        scf.if %kr_fill {
          func.call @flagos_load_shared_c8_key(%cast_39, %cast_40) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        }
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %reinterpret_cast_41 = memref.reinterpret_cast %arg11 to offset: [%99], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %106 = hivm.hir.pointer_cast(%c0_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
        %cast_42 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_43 = memref.cast %105 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_44 = memref.cast %106 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_int8_t_to_int32_t_tb(%cast_42, %cast_43, %true, %c128, %c128, %c128, %cast_44, %c-1_i64, %c0_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
        %cast_45 = memref.cast %106 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        %cast_46 = memref.cast %reinterpret_cast_41 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_qk_shared_scalar_s8(%cast_45, %cast_46, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_2) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd ffts_base_addr = %arg0
        hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
        %107 = arith.extsi %98 : i32 to i64
        %108 = arith.muli %107, %c2_i64 : i64
        %109 = arith.addi %108, %69 : i64
        %110 = arith.muli %109, %c16384_i64 : i64
        %111 = arith.index_cast %110 : i64 to index
        %c8_key_offset_3 = arith.addi %c8_first, %c8_three_tiles : index
        %reinterpret_cast_47 = memref.reinterpret_cast %arg4 to offset: [%c8_key_offset_3], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %112 = hivm.hir.pointer_cast(%c65536_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
        %cast_48 = memref.cast %reinterpret_cast_47 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %cast_49 = memref.cast %112 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        scf.if %kr_fill {
          func.call @flagos_load_shared_c8_key(%cast_48, %cast_49) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        }
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %113 = affine.apply #map5()[%47]
        %reinterpret_cast_50 = memref.reinterpret_cast %arg11 to offset: [%113], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %114 = hivm.hir.pointer_cast(%c0_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
        hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
        %cast_51 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_52 = memref.cast %112 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_53 = memref.cast %114 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_int8_t_to_int32_t_tb(%cast_51, %cast_52, %true, %c128, %c128, %c128, %cast_53, %c-1_i64, %c0_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
        %cast_54 = memref.cast %114 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        %cast_55 = memref.cast %reinterpret_cast_50 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_qk_shared_scalar_s8(%cast_54, %cast_55, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_3) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64 ffts_base_addr = %arg0
        scf.yield %packed_second_word : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      hivm.hir.set_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %reinterpret_cast_24 = memref.reinterpret_cast %arg5 to offset: [%c0], sizes: [256, 128], strides: [128, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      %kr_v0 = arith.constant 393216 : i64
      %kr_va = arith.select %kr_group, %kr_v0, %c81920_i64 : i64
      %84 = hivm.hir.pointer_cast(%kr_va) : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>>
      %cast_25 = memref.cast %reinterpret_cast_24 : memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      %cast_26 = memref.cast %84 : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      scf.if %kr_fill {
        func.call @flagos_load_resident_value(%cast_25, %cast_26, %packed_first_word, %11) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i32, i32) -> ()
      }
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64
      %85 = hivm.hir.pointer_cast(%c147456_i64) : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>>
      %packed_prob_start = memref.reinterpret_cast %arg12 to offset: [%47], sizes: [32768], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
      %packed_prob_start_view = memref.cast %packed_prob_start : memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
      %packed_prob_l1_start = memref.cast %85 : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      func.call @flagos_load_probability_nz(%packed_prob_start_view, %packed_prob_l1_start) : (memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
      hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      %86 = hivm.hir.pointer_cast(%c0_i64) : memref<8x8x16x16xf32, #hivm.address_space<cc>>
      hivm.hir.wait_flag[<PIPE_FIX>, <PIPE_M>, <EVENT_ID0>]
      %cast_30 = memref.cast %85 : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_31 = memref.cast %84 : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
      %cast_32 = memref.cast %86 : memref<8x8x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      func.call @mma_tile_bfloat16_t_to_float(%cast_30, %cast_31, %true, %c128, %c256, %c128, %cast_32, %c0_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c-1_i64, %c0_i8) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
      %lf_prime = arith.cmpi slt, %c2_i32, %43 : i32
      scf.if %lf_prime {
        %lf_boot_122 = arith.andi %c2_i32, %c1_i32 : i32
        %lf_boot_123 = arith.muli %lf_boot_122, %c32768_i32 : i32
        %lf_boot_124 = arith.index_cast %lf_boot_123 : i32 to index
        %lf_boot_125 = affine.apply #map7()[%47, %lf_boot_124]
        %lf_boot_c8_pair = arith.index_cast %c2_i32 : i32 to index
        %lf_boot_c8_page = arith.divui %lf_boot_c8_pair, %c8_two : index
        %lf_boot_c8_subpair = arith.remui %lf_boot_c8_pair, %c8_two : index
        %lf_boot_c8_page_offset = arith.muli %lf_boot_c8_page, %c8_page_bytes : index
        %lf_boot_c8_subpair_offset = arith.muli %lf_boot_c8_subpair, %c8_pair_bytes : index
        %lf_boot_c8_page_head = arith.addi %lf_boot_c8_page_offset, %c8_first : index
        %lf_boot_c8_next = arith.addi %lf_boot_c8_page_head, %lf_boot_c8_subpair_offset : index
        %lf_boot_c8_key_offset_4 = arith.addi %lf_boot_c8_next, %c0 : index
        %lf_boot_reinterpret_cast_47 = memref.reinterpret_cast %arg4 to offset: [%lf_boot_c8_key_offset_4], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_131 = hivm.hir.pointer_cast(%c212992_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
        %lf_boot_cast_48 = memref.cast %lf_boot_reinterpret_cast_47 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_cast_49 = memref.cast %lf_boot_131 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        func.call @flagos_load_shared_c8_key(%lf_boot_cast_48, %lf_boot_cast_49) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %lf_boot_reinterpret_cast_50 = memref.reinterpret_cast %arg11 to offset: [%lf_boot_125], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_132 = hivm.hir.pointer_cast(%c65536_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
        %lf_boot_cast_51 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %lf_boot_cast_52 = memref.cast %lf_boot_131 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %lf_boot_cast_53 = memref.cast %lf_boot_132 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_int8_t_to_int32_t_tb(%lf_boot_cast_51, %lf_boot_cast_52, %true, %c128, %c128, %c128, %lf_boot_cast_53, %c-1_i64, %c0_i64, %c-1_i64, %c1_i64, %c0_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
        %lf_boot_cast_54 = memref.cast %lf_boot_132 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        %lf_boot_cast_55 = memref.cast %lf_boot_reinterpret_cast_50 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_qk_shared_scalar_s8(%lf_boot_cast_54, %lf_boot_cast_55, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_4) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
        %lf_boot_qk_early_even = arith.cmpi eq, %lf_boot_122, %c0_i32 : i32
        scf.if %lf_boot_qk_early_even {
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even ffts_base_addr = %arg0
        } else {
        hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd ffts_base_addr = %arg0
        }
        %lf_boot_c8_key_offset_5 = arith.addi %lf_boot_c8_next, %c8_tile_bytes : index
        %lf_boot_reinterpret_cast_56 = memref.reinterpret_cast %arg4 to offset: [%lf_boot_c8_key_offset_5], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_138 = hivm.hir.pointer_cast(%c229376_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
        %lf_boot_cast_57 = memref.cast %lf_boot_reinterpret_cast_56 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_cast_58 = memref.cast %lf_boot_138 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        func.call @flagos_load_shared_c8_key(%lf_boot_cast_57, %lf_boot_cast_58) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %lf_boot_139 = affine.apply #map8()[%47, %lf_boot_124]
        %lf_boot_reinterpret_cast_59 = memref.reinterpret_cast %arg11 to offset: [%lf_boot_139], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %lf_boot_140 = hivm.hir.pointer_cast(%c65536_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
        %lf_boot_cast_60 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %lf_boot_cast_61 = memref.cast %lf_boot_138 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %lf_boot_cast_62 = memref.cast %lf_boot_140 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_int8_t_to_int32_t_tb(%lf_boot_cast_60, %lf_boot_cast_61, %true, %c128, %c128, %c128, %lf_boot_cast_62, %c-1_i64, %c0_i64, %c-1_i64, %c0_i64, %c0_i64, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
        %lf_boot_cast_63 = memref.cast %lf_boot_140 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        %lf_boot_cast_64 = memref.cast %lf_boot_reinterpret_cast_59 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_qk_shared_scalar_s8(%lf_boot_cast_63, %lf_boot_cast_64, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_5) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
        %lf_boot_141 = arith.cmpi eq, %lf_boot_122, %c0_i32 : i32
        scf.if %lf_boot_141 {
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64 ffts_base_addr = %arg0
        } else {
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64 ffts_base_addr = %arg0
        }
      }
      %hp_phase = arith.remui %40, %c256_i32 : i32
      %hp_hidden = arith.cmpi ule, %hp_phase, %c64_i32 : i32
      %hp_many = arith.cmpi sgt, %43, %c1_i32 : i32
      %hp_candidate = arith.andi %hp_hidden, %hp_many : i1
      %hp_cut = arith.andi %hp_candidate, %g_compact : i1
      %hp_last = arith.subi %43, %c1_i32 : i32
      %hp_stop = arith.select %hp_cut, %hp_last, %43 : i32
      %v_final = scf.for %arg20 = %c1_i32 to %hp_stop step %c1_i32 iter_args(%v_current = %v_second) -> (i32) : i32 {
        %87 = arith.index_cast %arg20 : i32 to index
        %88 = affine.apply #map6()[%87]
        %89 = arith.index_cast %88 : index to i64
        %90 = arith.addi %arg20, %c1_i32 : i32
        %91 = arith.cmpi slt, %90, %43 : i32
        %v_next = scf.if %91 -> (i32) {
          %packed_pair = arith.index_cast %90 : i32 to index
          %packed_next_descriptor = memref.reinterpret_cast %arg8 to offset: [%packed_pair], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
          %packed_next_word = memref.load %packed_next_descriptor[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
          %111 = arith.andi %packed_next_word, %packed_page_mask : i32
          %packed_next_shifted = arith.shrui %packed_next_word, %packed_right_shift : i32
          %121 = arith.andi %packed_next_shifted, %packed_page_mask : i32
          scf.yield %packed_next_word : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %92 = arith.muli %arg20, %c32768_i32 : i32
        %93 = arith.index_cast %92 : i32 to index
        %94 = affine.apply #map7()[%51, %93]
        %reinterpret_cast_36 = memref.reinterpret_cast %arg5 to offset: [%c0], sizes: [256, 128], strides: [128, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %96 = arith.andi %arg20, %c1_i32 : i32
        %97 = arith.cmpi eq, %96, %c0_i32 : i32
        %alt_v = arith.select %97, %c81920_i64, %c245760_i64 : i64
        %alt_p = arith.select %97, %c147456_i64, %c311296_i64 : i64
        %95 = hivm.hir.pointer_cast(%alt_v) : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>>
        %cast_37 = memref.cast %reinterpret_cast_36 : memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %cast_38 = memref.cast %95 : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %lf_idx = arith.addi %arg20, %c2_i32 : i32
        %lf_has = arith.cmpi slt, %lf_idx, %43 : i32
        scf.if %lf_has {
          %lk_c8_pair = arith.index_cast %lf_idx : i32 to index
          %lk_c8_page = arith.divui %lk_c8_pair, %c8_two : index
          %lk_c8_subpair = arith.remui %lk_c8_pair, %c8_two : index
          %lk_c8_page_offset = arith.muli %lk_c8_page, %c8_page_bytes : index
          %lk_c8_subpair_offset = arith.muli %lk_c8_subpair, %c8_pair_bytes : index
          %lk_c8_page_head = arith.addi %lk_c8_page_offset, %c8_first : index
          %lk_c8_next = arith.addi %lk_c8_page_head, %lk_c8_subpair_offset : index
          %lk_c8_key_offset_4 = arith.addi %lk_c8_next, %c0 : index
          %lk_reinterpret_cast_47 = memref.reinterpret_cast %arg4 to offset: [%lk_c8_key_offset_4], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %lk_slot = hivm.hir.pointer_cast(%c212992_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
          hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
          %lk_cast_48 = memref.cast %lk_reinterpret_cast_47 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %lk_cast_49 = memref.cast %lk_slot : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          func.call @flagos_load_shared_c8_key(%lk_cast_48, %lk_cast_49) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        }
        scf.if %97 {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64
        } else {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c11_i64
        }
        %98 = arith.muli %96, %c32768_i32 : i32
        %99 = arith.index_cast %98 : i32 to index
        %100 = affine.apply #map7()[%47, %99]
        %101 = hivm.hir.pointer_cast(%alt_p) : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>>
        %packed_prob_loop = memref.reinterpret_cast %arg12 to offset: [%100], sizes: [32768], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_loop_view = memref.cast %packed_prob_loop : memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_l1_loop = memref.cast %101 : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        func.call @flagos_load_probability_nz(%packed_prob_loop_view, %packed_prob_l1_loop) : (memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        scf.if %lf_has {
          %lf_iter = arith.extsi %arg20 : i32 to i64
          %lf_next_122 = arith.andi %lf_idx, %c1_i32 : i32
          %lf_next_123 = arith.muli %lf_next_122, %c32768_i32 : i32
          %lf_next_124 = arith.index_cast %lf_next_123 : i32 to index
          %lf_next_125 = affine.apply #map7()[%47, %lf_next_124]
          %lf_next_c8_pair = arith.index_cast %lf_idx : i32 to index
          %lf_next_c8_page = arith.divui %lf_next_c8_pair, %c8_two : index
          %lf_next_c8_subpair = arith.remui %lf_next_c8_pair, %c8_two : index
          %lf_next_c8_page_offset = arith.muli %lf_next_c8_page, %c8_page_bytes : index
          %lf_next_c8_subpair_offset = arith.muli %lf_next_c8_subpair, %c8_pair_bytes : index
          %lf_next_c8_page_head = arith.addi %lf_next_c8_page_offset, %c8_first : index
          %lf_next_c8_next = arith.addi %lf_next_c8_page_head, %lf_next_c8_subpair_offset : index
          %lf_next_131 = hivm.hir.pointer_cast(%c212992_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
          %lf_next_reinterpret_cast_50 = memref.reinterpret_cast %arg11 to offset: [%lf_next_125], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %lf_next_132 = hivm.hir.pointer_cast(%c65536_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
          %lf_next_cast_51 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          %lf_next_cast_52 = memref.cast %lf_next_131 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          %lf_next_cast_53 = memref.cast %lf_next_132 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
          func.call @mma_tile_int8_t_to_int32_t_tb(%lf_next_cast_51, %lf_next_cast_52, %true, %c128, %c128, %c128, %lf_next_cast_53, %c-1_i64, %c0_i64, %c-1_i64, %c1_i64, %lf_iter, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
          %lf_next_cast_54 = memref.cast %lf_next_132 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
          %lf_next_cast_55 = memref.cast %lf_next_reinterpret_cast_50 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          func.call @flagos_qk_shared_scalar_s8(%lf_next_cast_54, %lf_next_cast_55, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_4) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
          %lf_next_qk_early_even = arith.cmpi eq, %lf_next_122, %c0_i32 : i32
          scf.if %lf_next_qk_early_even {
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even ffts_base_addr = %arg0
          } else {
          hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd ffts_base_addr = %arg0
          }
          %lf_next_c8_key_offset_5 = arith.addi %lf_next_c8_next, %c8_tile_bytes : index
          %lf_next_reinterpret_cast_56 = memref.reinterpret_cast %arg4 to offset: [%lf_next_c8_key_offset_5], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %lf_next_138 = hivm.hir.pointer_cast(%c229376_i64) : memref<4x8x16x32xi8, #hivm.address_space<cbuf>>
          hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
          %lf_next_cast_57 = memref.cast %lf_next_reinterpret_cast_56 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %lf_next_cast_58 = memref.cast %lf_next_138 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          func.call @flagos_load_shared_c8_key(%lf_next_cast_57, %lf_next_cast_58) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
          %lf_next_139 = affine.apply #map8()[%47, %lf_next_124]
          %lf_next_reinterpret_cast_59 = memref.reinterpret_cast %arg11 to offset: [%lf_next_139], sizes: [128, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %lf_next_140 = hivm.hir.pointer_cast(%c65536_i64) : memref<8x8x16x16xi32, #hivm.address_space<cc>>
          %lf_next_cast_60 = memref.cast %55 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          %lf_next_cast_61 = memref.cast %lf_next_138 : memref<4x8x16x32xi8, #hivm.address_space<cbuf>> to memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
          %lf_next_cast_62 = memref.cast %lf_next_140 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
          func.call @mma_tile_int8_t_to_int32_t_tb(%lf_next_cast_60, %lf_next_cast_61, %true, %c128, %c128, %c128, %lf_next_cast_62, %c-1_i64, %c0_i64, %c-1_i64, %c0_i64, %lf_iter, %c-1_i64, %c-1_i64, %qk_unit_flag) : (memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
          %lf_next_cast_63 = memref.cast %lf_next_140 : memref<8x8x16x16xi32, #hivm.address_space<cc>> to memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
          %lf_next_cast_64 = memref.cast %lf_next_reinterpret_cast_59 : memref<128x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          func.call @flagos_qk_shared_scalar_s8(%lf_next_cast_63, %lf_next_cast_64, %c0_i64, %c0_i64, %false, %qk_unit_flag, %kdeq_scratch_5) : (memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) -> ()
          %lf_next_141 = arith.cmpi eq, %lf_next_122, %c0_i32 : i32
          scf.if %lf_next_141 {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64 ffts_base_addr = %arg0
          } else {
            hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64 ffts_base_addr = %arg0
          }
        }
        func.call @flagos_load_resident_value(%cast_37, %cast_38, %v_current, %11) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i32, i32) -> ()
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %cast_42 = memref.cast %101 : memref<16x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_43 = memref.cast %95 : memref<8x16x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_44 = memref.cast %86 : memref<8x8x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_bfloat16_t_to_float(%cast_42, %cast_43, %false, %c128, %c256, %c128, %cast_44, %c0_i64, %c-1_i64, %c-1_i64, %c2_i64, %89, %c-1_i64, %c-1_i64, %c0_i8) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
        scf.yield %v_next : i32
      }
      scf.if %hp_cut {
        %87 = arith.index_cast %hp_last : i32 to index
        %88 = affine.apply #map6()[%87]
        %89 = arith.index_cast %88 : index to i64
        %reinterpret_cast_36 = memref.reinterpret_cast %arg5 to offset: [%c0], sizes: [256, 128], strides: [128, 1] : memref<?xbf16, #hivm.address_space<gm>> to memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
        %96 = arith.andi %hp_last, %c1_i32 : i32
        %97 = arith.cmpi eq, %96, %c0_i32 : i32
        %alt_v = arith.select %97, %c81920_i64, %c245760_i64 : i64
        %alt_p = arith.select %97, %c147456_i64, %c311296_i64 : i64
        %95 = hivm.hir.pointer_cast(%alt_v) : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        %cast_37 = memref.cast %reinterpret_cast_36 : memref<256x128xbf16, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
        %cast_38 = memref.cast %95 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        scf.if %97 {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64
        } else {
          hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c11_i64
        }
        %98 = arith.muli %96, %c32768_i32 : i32
        %99 = arith.index_cast %98 : i32 to index
        %100 = affine.apply #map7()[%47, %99]
        %101 = hivm.hir.pointer_cast(%alt_p) : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        %packed_prob_loop = memref.reinterpret_cast %arg12 to offset: [%100], sizes: [16384], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<16384xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_loop_view = memref.cast %packed_prob_loop : memref<16384xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_l1_loop = memref.cast %101 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        func.call @zw_half_prob(%packed_prob_loop_view, %packed_prob_l1_loop) : (memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) -> ()
        func.call @zw_half_value(%cast_37, %cast_38, %v_final, %11) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i32, i32) -> ()
        hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
        hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
        %cast_42 = memref.cast %101 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_43 = memref.cast %95 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>> to memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>
        %cast_44 = memref.cast %86 : memref<8x8x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
        func.call @mma_tile_bfloat16_t_to_float(%cast_42, %cast_43, %false, %c128, %c128, %c128, %cast_44, %c0_i64, %c-1_i64, %c-1_i64, %c2_i64, %89, %c-1_i64, %c-1_i64, %c0_i8) : (memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) -> ()
      }
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID1>]
      hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID2>]
      hivm.hir.set_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %reinterpret_cast_33 = memref.reinterpret_cast %arg15 to offset: [%54], sizes: [128, 128], strides: [128, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<128x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.wait_flag[<PIPE_M>, <PIPE_FIX>, <EVENT_ID0>]
      %cast_34 = memref.cast %86 : memref<8x8x16x16xf32, #hivm.address_space<cc>> to memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>
      %cast_35 = memref.cast %reinterpret_cast_33 : memref<128x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
      func.call @flagos_write_pv_bf16(%cast_34, %cast_35, %c0_i64, %c0_i64, %false, %c0_i8) : (memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8) -> ()
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = %prefill_pv_ready ffts_base_addr = %arg0
    }
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    }
    func.call @flagos_qk_restore_layout(%qk_layout_ctrl) : (i64) -> ()
    return
  }
  func.func private @flagos_load_shared_c8_key(memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @flagos_load_query_heads(memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @mma_tile_int8_t_to_int32_t_tb(memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @flagos_qk_enter_n_first() -> i64 attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
  func.func private @flagos_qk_restore_layout(i64) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>}
  func.func private @flagos_qk_shared_scalar_s8(memref<?x?x?x?xi32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8, i64) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @nd2nz_bfloat16_t(memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @flagos_load_resident_value(memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i32, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @zw_half_value(memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i32, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @mma_tile_bfloat16_t_to_float(memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>, i1, index, index, index, memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, i64, i64, i64, i64, i64, i64, i64, i8) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @fixpipe_nz2nd_float_to_float_4d_to_2d(memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @flagos_write_pv_bf16(memref<?x?x?x?xf32, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cc>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i64, i64, i1, i8) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @broadcast_scalar_float_to_1d(f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @load_gm_to_ubuf_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f32, index) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vmuls_vs_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vcast_float_to_half_1d_with_mode(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @copy_ubuf_to_ubuf_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @load_gm_to_ubuf_1d_half(memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f16, index) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vmul_2d_half(memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vcast_half_to_float_1d_with_mode(memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vexp_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vcast_float_to_bfloat16_t_1d_with_mode(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vmins_vs_1d_int16_t(memref<?xi16, strided<[?], offset: ?>, #hivm.address_space<ub>>, i16, memref<?xi16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xi16, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @store_ubuf_to_gm_2d_bfloat16_t(memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vadd_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @enablevc_reduce_sum_ar_float(memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vcmp_gt_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xi1, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @vsel_ss_1d_float(memref<?xi1, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32, f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @store_ubuf_to_gm_1d_float(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_mask_causal_weights(i64, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}
  func.func private @flagos_gather_qscale(i64, i64, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>}
  func.func private @flagos_prefill_epilogue(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, i64, f32, i32, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_load_probability_nz(memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @zw_half_prob(memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?x?x?x?xbf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<cbuf>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIC>, llvm.emit_c_interface}
  func.func private @flagos_store_probability_nz(memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_cast_probability_nz(memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_make_nd_qscale(memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_mul_nd_qscale(memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface}
  func.func private @flagos_load_score_nd_s8(memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, memref.enable_ptr_interface = false}
  func.func private @flagos_cast_score_nd_s8(memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) attributes {hacc.always_inline, hivm.func_core_type = #hivm.func_core_type<AIV>, llvm.emit_c_interface, memref.enable_ptr_interface = false}
  func.func @token_prefill_carried_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xi32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg11: memref<?xi8, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg12: memref<?xbf16, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg13: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg14: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg15: memref<?xf32, #hivm.address_space<gm>> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false]> : vector<20xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f16
    %c186112_i64 = arith.constant 186112 : i64
    %c185856_i64 = arith.constant 185856 : i64
    %c169216_i64 = arith.constant 169216 : i64
    %c168960_i64 = arith.constant 168960 : i64
    %c152320_i64 = arith.constant 152320 : i64
    %c119552_i64 = arith.constant 119552 : i64
    %c117504_i64 = arith.constant 117504 : i64
    %c101120_i64 = arith.constant 101120 : i64
    %c84480_i64 = arith.constant 84480 : i64
    %c51712_i64 = arith.constant 51712 : i64
    %c49664_i64 = arith.constant 49664 : i64
    %c33280_i64 = arith.constant 33280 : i64
    %c185600_i64 = arith.constant 185600 : i64
    %c33024_i64 = arith.constant 33024 : i64
    %c256_i64 = arith.constant 256 : i64
    %c0_i64 = arith.constant 0 : i64
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c27776_i16 = arith.constant 27776 : i16
    %c8192_i32 = arith.constant 8192 : i32
    %c11_i64 = arith.constant 11 : i64
    %c8_i64 = arith.constant 8 : i64
    %c5_i64 = arith.constant 5 : i64
    %c4_i64 = arith.constant 4 : i64
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 11.3137083 : f32
    %score_scratch_addr = arith.constant 187392 : i64
    %c128_i64 = arith.constant 128 : i64
    %c8_i32 = arith.constant 8 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c32768_i32 = arith.constant 32768 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c65536_i64 = arith.constant 65536 : i64
    %cst_2 = arith.constant 0.000000e+00 : f32
    hivm.hir.set_ffts_base_addr %arg0
    %qk_page_even = arith.constant 6 : i64
    %qk_page_odd = arith.constant 7 : i64
    %packed_valid_left = arith.constant 268435456 : i32
    %packed_valid_right = arith.constant 536870912 : i32
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.divsi %1, %arg19 : i32
    %gw64 = arith.constant 64 : i32
    %gh7 = arith.constant 7 : i32
    %gw_match = arith.cmpi eq, %arg17, %gw64 : i32
    %gh_match = arith.cmpi eq, %arg18, %gh7 : i32
    %gxy_match = arith.andi %gw_match, %gh_match : i1
    %gz_match = arith.cmpi eq, %arg19, %c1_i32 : i32
    %go_match = arith.cmpi eq, %arg16, %c0_i32 : i32
    %gxyo = arith.andi %gxy_match, %go_match : i1
    %g_compact = arith.andi %gxyo, %gz_match : i1
    %g_width = arith.select %g_compact, %c128_i32, %arg17 : i32
    %kr_four = arith.constant 4 : i32
    %kr_n = arith.constant 192 : i32
    %kr_skip = arith.constant 576 : i32
    %kr_end = arith.constant 448 : i32
    %kr_grid = arith.cmpi eq, %g_width, %c128_i32 : i32
    %kr_unit = arith.cmpi eq, %arg19, %c1_i32 : i32
    %kr_origin = arith.cmpi eq, %arg16, %c0_i32 : i32
    %kr_shape = arith.andi %kr_grid, %kr_unit : i1
    %kr_enabled = arith.andi %kr_shape, %kr_origin : i1
    %kr_in = arith.cmpi ult, %2, %kr_n : i32
    %kr_group = arith.andi %kr_enabled, %kr_in : i1
    %kr_out = arith.cmpi uge, %2, %kr_end : i32
    %kr_empty = arith.andi %kr_enabled, %kr_out : i1
    %kr_lanes = arith.select %kr_group, %kr_four, %c1_i32 : i32
    %kr_count = arith.select %kr_empty, %c0_i32, %kr_lanes : i32
    %kr_first = arith.muli %2, %kr_four : i32
    %kr_tail = arith.addi %2, %kr_skip : i32
    %kr_begin = arith.select %kr_in, %kr_first, %kr_tail : i32
    %kr_base = arith.select %kr_enabled, %kr_begin, %2 : i32
    scf.for %kr_lane = %c0_i32 to %kr_count step %c1_i32 : i32 {
      %kr_id = arith.addi %kr_base, %kr_lane : i32
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
    hivm.hir.set_mask_norm
    hivm.hir.set_mask_norm
    %dispatch_groups_per_kv = arith.constant 4 : i32
    %dispatch_tasks_per_kv = arith.muli %g_width, %dispatch_groups_per_kv : i32
    %dispatch_kv = arith.divsi %kr_id, %dispatch_tasks_per_kv : i32
    %dispatch_inside_kv = arith.remsi %kr_id, %dispatch_tasks_per_kv : i32
    %dispatch_head_first = arith.muli %dispatch_kv, %dispatch_groups_per_kv : i32
    %dispatch_head_lane = arith.remsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %3 = arith.addi %dispatch_head_first, %dispatch_head_lane : i32
    %dispatch_forward = arith.divsi %dispatch_inside_kv, %dispatch_groups_per_kv : i32
    %dispatch_last = arith.subi %g_width, %c1_i32 : i32
    %dispatch_reverse = arith.subi %dispatch_last, %dispatch_forward : i32
    %dispatch_second = arith.cmpi ne, %dispatch_kv, %c0_i32 : i32
    %zw_tail_len = arith.constant 96 : i32
    %zw_columns = arith.constant 6 : i32
    %zw_rows = arith.constant 16 : i32
    %zw_full = arith.cmpi sge, %g_width, %zw_tail_len : i32
    %zw_tail = arith.cmpi slt, %dispatch_reverse, %zw_tail_len : i32
    %zw_permute = arith.andi %zw_full, %zw_tail : i1
    %zw_column = arith.remui %dispatch_reverse, %zw_columns : i32
    %zw_row = arith.divui %dispatch_reverse, %zw_columns : i32
    %zw_base = arith.muli %zw_column, %zw_rows : i32
    %zw_tile = arith.addi %zw_base, %zw_row : i32
    %zw_second_tile = arith.select %zw_permute, %zw_tile, %dispatch_reverse : i32
    %6 = arith.select %dispatch_second, %zw_second_tile, %dispatch_forward : i32
    %7 = hivm.hir.pointer_cast(%c0_i64) : memref<64xf32, #hivm.address_space<ub>>
    %cast = memref.cast %7 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    func.call @broadcast_scalar_float_to_1d(%cst_2, %cast) : (f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
    %8 = hivm.hir.pointer_cast(%c256_i64) : memref<64x128xf32, #hivm.address_space<ub>>
    %collapse_shape = memref.collapse_shape %8 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
    %cast_3 = memref.cast %collapse_shape : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    func.call @broadcast_scalar_float_to_1d(%cst_2, %cast_3) : (f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
    %9 = arith.addi %arg16, %6 : i32
    %10 = arith.divsi %3, %c8_i32 : i32
    %11 = arith.muli %3, %c128_i32 : i32
    %12 = arith.addi %11, %9 : i32
    %13 = arith.extsi %12 : i32 to i64
    %14 = arith.muli %3, %g_width : i32
    %15 = arith.addi %14, %6 : i32
    %16 = arith.extsi %15 : i32 to i64
    %17 = arith.index_cast %10 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg10 to offset: [%17], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %18 = memref.load %reinterpret_cast[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %19 = affine.apply #map()[%17]
    %reinterpret_cast_4 = memref.reinterpret_cast %arg10 to offset: [%19], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %20 = memref.load %reinterpret_cast_4[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %21 = arith.subi %20, %18 : i32
    %22 = arith.cmpi sge, %18, %c0_i32 : i32
    %23 = arith.cmpi sle, %20, %c8192_i32 : i32
    %24 = arith.andi %22, %23 : i1
    %25 = arith.cmpi sgt, %21, %c0_i32 : i32
    %26 = arith.andi %24, %25 : i1
    %27 = arith.cmpi sle, %21, %c8192_i32 : i32
    %28 = arith.andi %26, %27 : i1
    %29 = arith.select %28, %21, %c0_i32 : i32
    %30 = arith.muli %9, %c64_i32 : i32
    %reinterpret_cast_5 = memref.reinterpret_cast %arg9 to offset: [%17], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %31 = memref.load %reinterpret_cast_5[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %32 = arith.maxsi %31, %c0_i32 : i32
    %33 = arith.minsi %32, %c32768_i32 : i32
    %34 = arith.subi %33, %29 : i32
    %35 = arith.addi %30, %c64_i32 : i32
    %36 = arith.cmpi sle, %35, %29 : i32
    %37 = arith.cmpi sge, %34, %c0_i32 : i32
    %38 = arith.andi %36, %37 : i1
    %39 = arith.addi %34, %30 : i32
    %40 = arith.addi %39, %c256_i32 : i32
    %41 = arith.divsi %40, %c256_i32 : i32
    %42 = arith.select %38, %41, %c0_i32 : i32
    %43 = arith.muli %10, %c256_i32 : i32
    %44 = arith.index_cast %43 : i32 to index
    %45 = arith.muli %16, %c65536_i64 : i64
    %46 = arith.index_cast %45 : i64 to index
    %47 = hivm.hir.get_sub_block_idx -> i64
    %48 = arith.trunci %47 : i64 to i32
    %49 = arith.muli %48, %c64_i32 : i32
    %50 = arith.muli %13, %c128_i64 : i64
    %51 = arith.index_cast %50 : i64 to index
    %52 = arith.index_cast %49 : i32 to index
    %53 = affine.apply #map7()[%51, %52]
    %qscale_heads = arith.constant 16 : i32
    %qscale_subquery = arith.muli %48, %c32_i32 : i32
    %qscale_query_begin = arith.addi %18, %30 : i32
    %qscale_token_begin = arith.addi %qscale_query_begin, %qscale_subquery : i32
    %qscale_token = arith.select %38, %qscale_token_begin, %c0_i32 : i32
    %qscale_elements = arith.muli %qscale_token, %qscale_heads : i32
    %qscale_index = arith.index_cast %qscale_elements : i32 to index
    %qscale_source = memref.reinterpret_cast %arg6 to offset: [%qscale_index], sizes: [512], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<512xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %qscale_source_dyn = memref.cast %qscale_source : memref<512xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    %qscale_stage = hivm.hir.pointer_cast(%c169216_i64) : memref<512xf32, #hivm.address_space<ub>>
    %qscale_stage_dyn = memref.cast %qscale_stage : memref<512xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    %54 = hivm.hir.pointer_cast(%c33024_i64) : memref<64xf32, #hivm.address_space<ub>>
    func.call @load_gm_to_ubuf_1d_float(%qscale_source_dyn, %qscale_stage_dyn, %c0_i32, %cst_2, %c0) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f32, index) -> ()
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %55 = hivm.hir.pointer_cast(%c33024_i64) : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %qscale_group = arith.remsi %3, %c8_i32 : i32
    %qscale_first_head = arith.muli %qscale_group, %c2_i32 : i32
    func.call @flagos_gather_qscale(%c169216_i64, %c33024_i64, %qscale_first_head) : (i64, i64, i32) -> ()
    %56 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
    %cast_9 = memref.cast %54 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    %cast_10 = memref.cast %55 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    %cast_11 = memref.cast %56 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    func.call @vmuls_vs_1d_float(%cast_9, %cst_1, %cast_10, %cast_11) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
    %57 = hivm.hir.pointer_cast(%c33024_i64) : memref<64xf16, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    %cast_12 = memref.cast %55 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    %cast_13 = memref.cast %57 : memref<64xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
    func.call @vcast_float_to_half_1d_with_mode(%cast_12, %cast_13, %c0_i32) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
    %shared_q_scale_buffer = hivm.hir.pointer_cast(%c49664_i64) : memref<1024xf16, #hivm.address_space<ub>>
    %shared_q_scale = memref.cast %shared_q_scale_buffer : memref<1024xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
    hivm.hir.pipe_barrier[<PIPE_V>]
    func.call @flagos_make_nd_qscale(%cast_13, %shared_q_scale) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
    %58 = hivm.hir.pointer_cast(%c185600_i64) : memref<64xf32, #hivm.address_space<ub>>
    %cast_14 = memref.cast %7 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    %cast_15 = memref.cast %58 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
    func.call @copy_ubuf_to_ubuf_1d_float(%cast_14, %cast_15, %c0_i32, %cst_2) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f32) -> ()
    hivm.hir.pipe_barrier[<PIPE_V>]
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
    %query_in_pair = arith.remsi %39, %c256_i32 : i32
    %subblock_first_token = arith.muli %48, %c32_i32 : i32
    %first_token_in_pair = arith.addi %query_in_pair, %subblock_first_token : i32
    %visible_left = arith.addi %first_token_in_pair, %c1_i32 : i32
    %visible_right = arith.subi %visible_left, %c128_i32 : i32
    %partial_left = arith.cmpi slt, %visible_left, %c128_i32 : i32
    %some_right = arith.cmpi sgt, %visible_right, %c0_i32 : i32
    %last_pair = arith.subi %42, %c1_i32 : i32
    %hp_hidden = arith.cmpi ule, %query_in_pair, %c64_i32 : i32
    %hp_many = arith.cmpi sgt, %42, %c1_i32 : i32
    %hp_candidate = arith.andi %hp_hidden, %hp_many : i1
    %hp_cut = arith.andi %hp_candidate, %g_compact : i1
    %pagefast_index = arith.constant 131 : index
    %pagefast_view = memref.reinterpret_cast %arg8 to offset: [%pagefast_index], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %pagefast_word = memref.load %pagefast_view[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %pagefast_all_valid = arith.cmpi ne, %pagefast_word, %c0_i32 : i32
    %59 = scf.if %pagefast_all_valid -> (memref<64xf32, #hivm.address_space<ub>>) {
      %prefix_count = arith.maxsi %last_pair, %c0_i32 : i32
      %lag_99 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
      %lag_collapse_shape_54 = memref.collapse_shape %lag_99 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
      %lag_100 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
      %lag_cast_57 = memref.cast %lag_collapse_shape_54 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
      %lag_cast_58 = memref.cast %lag_100 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
      scf.for %arg20 = %c0_i32 to %prefix_count step %c1_i32 : i32 {
        %63 = arith.andi %arg20, %c1_i32 : i32
        %64 = arith.cmpi eq, %63, %c0_i32 : i32
        scf.if %64 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even
        } else {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd
        }
        %73 = arith.constant true
        %82 = arith.constant true
        %83 = arith.muli %63, %c32768_i32 : i32
        %84 = arith.index_cast %83 : i32 to index
        %85 = scf.if %73 -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %105 = affine.apply #map9()[%46, %84, %52]
          %reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %106 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %score_src = memref.cast %reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %score_dst = memref.cast %score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%score_src, %score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %107 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %cast_72 = memref.cast %106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %cast_74 = memref.cast %107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%score_dst, %cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          scf.if %64 {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64
          } else {
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64
          }
          %early_105 = affine.apply #map11()[%46, %84, %52]
          %early_reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%early_105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %early_106 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %early_score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %early_score_src = memref.cast %early_reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %early_score_dst = memref.cast %early_score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%early_score_src, %early_score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          %lag_prev = arith.cmpi sgt, %arg20, %c0_i32 : i32
          scf.if %lag_prev {
            func.call @vadd_1d_float(%cast_3, %lag_cast_57, %cast_3, %lag_cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          }
          %109 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          %early_107 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %early_cast_72 = memref.cast %early_106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %early_cast_74 = memref.cast %early_107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%early_score_dst, %early_cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          %110 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          func.call @flagos_mul_nd_qscale(%early_cast_72, %early_cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          scf.yield %8 : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %86 = hivm.hir.pointer_cast(%c84480_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_30 = memref.collapse_shape %85 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_31 = memref.collapse_shape %86 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_32 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_33 = memref.cast %collapse_shape_31 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_32, %cast_33) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_40 = memref.cast %86 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %packed_prob_offset = affine.apply #map7()[%46, %84]
        %packed_prob = memref.reinterpret_cast %arg12 to offset: [%packed_prob_offset], sizes: [32768], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_view = memref.cast %packed_prob : memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_store_probability_nz(%cast_40, %packed_prob_view, %49, %c0_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        %92 = scf.if %82 -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %107 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %109 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          %110 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          scf.yield %8 : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %93 = hivm.hir.pointer_cast(%c152320_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_42 = memref.collapse_shape %92 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_43 = memref.collapse_shape %93 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_44 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_45 = memref.cast %collapse_shape_43 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_44, %cast_45) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_52 = memref.cast %93 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_store_probability_nz(%cast_52, %packed_prob_view, %49, %c1_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        %99 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
        %collapse_shape_54 = memref.collapse_shape %99 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %100 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
        %cast_55 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_56 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_57 = memref.cast %collapse_shape_54 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_58 = memref.cast %100 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @vadd_1d_float(%cast_55, %cast_56, %cast_57, %cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        scf.if %64 {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64 ffts_base_addr = %arg0
        } else {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c11_i64 ffts_base_addr = %arg0
        }
      }
      %lag_nonempty = arith.cmpi sgt, %prefix_count, %c0_i32 : i32
      scf.if %lag_nonempty {
        hivm.hir.pipe_barrier[<PIPE_V>]
        func.call @vadd_1d_float(%cast_3, %lag_cast_57, %cast_3, %lag_cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.pipe_barrier[<PIPE_V>]
      }
      %has_pair = arith.cmpi sgt, %42, %c0_i32 : i32
      scf.if %has_pair {
        %63 = arith.andi %last_pair, %c1_i32 : i32
        %64 = arith.cmpi eq, %63, %c0_i32 : i32
        scf.if %64 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even
        } else {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd
        }
        %73 = arith.constant true
        %82 = arith.constant true
        %83 = arith.muli %63, %c32768_i32 : i32
        %84 = arith.index_cast %83 : i32 to index
        %85 = scf.if %73 -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %105 = affine.apply #map9()[%46, %84, %52]
          %reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %106 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %score_src = memref.cast %reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %score_dst = memref.cast %score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%score_src, %score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %107 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %cast_72 = memref.cast %106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %cast_74 = memref.cast %107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%score_dst, %cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          %109 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          %110 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.if %partial_left {
            hivm.hir.pipe_barrier[<PIPE_V>]
            func.call @flagos_mask_causal_weights(%c51712_i64, %visible_left) : (i64, i32) -> ()
          }
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          scf.yield %8 : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %86 = hivm.hir.pointer_cast(%c84480_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_30 = memref.collapse_shape %85 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_31 = memref.collapse_shape %86 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_32 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_33 = memref.cast %collapse_shape_31 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_32, %cast_33) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_40 = memref.cast %86 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %packed_prob_offset = affine.apply #map7()[%46, %84]
        %packed_prob = memref.reinterpret_cast %arg12 to offset: [%packed_prob_offset], sizes: [32768], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_view = memref.cast %packed_prob : memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_store_probability_nz(%cast_40, %packed_prob_view, %49, %c0_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        scf.if %64 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64
        } else {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64
        }
        %92 = scf.if %some_right -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %105 = affine.apply #map11()[%46, %84, %52]
          %reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %106 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %score_src = memref.cast %reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %score_dst = memref.cast %score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%score_src, %score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %107 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %cast_72 = memref.cast %106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %cast_74 = memref.cast %107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%score_dst, %cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          %109 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          %110 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.if %some_right {
            hivm.hir.pipe_barrier[<PIPE_V>]
            func.call @flagos_mask_causal_weights(%c119552_i64, %visible_right) : (i64, i32) -> ()
          }
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          hivm.hir.pipe_barrier[<PIPE_V>]
          %empty_right = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %empty_flat = memref.collapse_shape %empty_right [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          %empty_dyn = memref.cast %empty_flat : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @broadcast_scalar_float_to_1d(%cst_2, %empty_dyn) : (f32, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.yield %empty_right : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %93 = hivm.hir.pointer_cast(%c152320_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_42 = memref.collapse_shape %92 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_43 = memref.collapse_shape %93 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_44 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_45 = memref.cast %collapse_shape_43 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_44, %cast_45) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_52 = memref.cast %93 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %hp_true = arith.constant true
        %hp_store = arith.xori %hp_cut, %hp_true : i1
        scf.if %hp_store {
          func.call @flagos_store_probability_nz(%cast_52, %packed_prob_view, %49, %c1_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        }
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        %99 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
        %collapse_shape_54 = memref.collapse_shape %99 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %100 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
        %cast_55 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_56 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_57 = memref.cast %collapse_shape_54 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_58 = memref.cast %100 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @vadd_1d_float(%cast_55, %cast_56, %cast_57, %cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.pipe_barrier[<PIPE_V>]
        func.call @vadd_1d_float(%cast_3, %cast_57, %cast_3, %cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.pipe_barrier[<PIPE_V>]
        scf.if %64 {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64 ffts_base_addr = %arg0
        } else {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c11_i64 ffts_base_addr = %arg0
        }
      }
      %den_rows = hivm.hir.pointer_cast(%c168960_i64) : memref<64x1xf32, #hivm.address_space<ub>>
      %den_tmp = hivm.hir.pointer_cast(%c169216_i64) : memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      %den_src = memref.cast %8 : memref<64x128xf32, #hivm.address_space<ub>> to memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
      %den_dst = memref.cast %den_rows : memref<64x1xf32, #hivm.address_space<ub>> to memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
      %den_work = memref.cast %den_tmp : memref<4096xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
      func.call @enablevc_reduce_sum_ar_float(%den_src, %den_dst, %den_work, %cst_2) : (memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32) -> ()
      %den_flat = memref.collapse_shape %den_rows [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.pipe_barrier[<PIPE_V>]
      %den_out = memref.cast %den_flat : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
      func.call @copy_ubuf_to_ubuf_1d_float(%den_out, %cast_15, %c0_i32, %cst_2) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32, f32) -> ()
      hivm.hir.pipe_barrier[<PIPE_V>]
      scf.yield %58 : memref<64xf32, #hivm.address_space<ub>>
    } else {
      %pagefast_masked = scf.for %arg20 = %c0_i32 to %42 step %c1_i32 iter_args(%arg21 = %58) -> (memref<64xf32, #hivm.address_space<ub>>)  : i32 {
        %63 = arith.andi %arg20, %c1_i32 : i32
        %64 = arith.cmpi eq, %63, %c0_i32 : i32
        scf.if %64 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_even
        } else {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %qk_page_odd
        }
        %packed_pair = arith.index_cast %arg20 : i32 to index
        %packed_current_descriptor = memref.reinterpret_cast %arg8 to offset: [%packed_pair], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_current_word = memref.load %packed_current_descriptor[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_has_left = arith.andi %packed_current_word, %packed_valid_left : i32
        %73 = arith.cmpi ne, %packed_has_left, %c0_i32 : i32
        %packed_has_right = arith.andi %packed_current_word, %packed_valid_right : i32
        %82 = arith.cmpi ne, %packed_has_right, %c0_i32 : i32
        %83 = arith.muli %63, %c32768_i32 : i32
        %84 = arith.index_cast %83 : i32 to index
        %is_tail = arith.cmpi eq, %arg20, %last_pair : i32
        %mask_left = arith.andi %is_tail, %partial_left : i1
        %is_prefix = arith.cmpi ne, %arg20, %last_pair : i32
        %needed_right = arith.ori %is_prefix, %some_right : i1
        %valid_right = arith.andi %82, %needed_right : i1
        %mask_right = arith.andi %is_tail, %some_right : i1
        %85 = scf.if %73 -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %105 = affine.apply #map9()[%46, %84, %52]
          %reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %106 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %score_src = memref.cast %reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %score_dst = memref.cast %score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%score_src, %score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %107 = hivm.hir.pointer_cast(%c33280_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %cast_72 = memref.cast %106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %cast_74 = memref.cast %107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%score_dst, %cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          %109 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
          %110 = hivm.hir.pointer_cast(%c51712_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.if %mask_left {
            hivm.hir.pipe_barrier[<PIPE_V>]
            func.call @flagos_mask_causal_weights(%c51712_i64, %visible_left) : (i64, i32) -> ()
          }
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          scf.yield %8 : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %86 = hivm.hir.pointer_cast(%c84480_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_30 = memref.collapse_shape %85 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_31 = memref.collapse_shape %86 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_32 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_33 = memref.cast %collapse_shape_31 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_32, %cast_33) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_40 = memref.cast %86 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %packed_prob_offset = affine.apply #map7()[%46, %84]
        %packed_prob = memref.reinterpret_cast %arg12 to offset: [%packed_prob_offset], sizes: [32768], strides: [1] : memref<?xbf16, #hivm.address_space<gm>> to memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>>
        %packed_prob_view = memref.cast %packed_prob : memref<32768xbf16, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
        func.call @flagos_store_probability_nz(%cast_40, %packed_prob_view, %49, %c0_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
        scf.if %64 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c4_i64
        } else {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %c5_i64
        }
        %92 = scf.if %valid_right -> (memref<64x128xf32, #hivm.address_space<ub>>) {
          %105 = affine.apply #map11()[%46, %84, %52]
          %reinterpret_cast_67 = memref.reinterpret_cast %arg11 to offset: [%105], sizes: [64, 128], strides: [128, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>>
          %106 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          %score_raw = hivm.hir.pointer_cast(%score_scratch_addr) : memref<8192xi8, #hivm.address_space<ub>>
          %score_src = memref.cast %reinterpret_cast_67 : memref<64x128xi8, strided<[128, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>
          %score_dst = memref.cast %score_raw : memref<8192xi8, #hivm.address_space<ub>> to memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          func.call @flagos_load_score_nd_s8(%score_src, %score_dst) : (memref<?x?xi8, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>, memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %107 = hivm.hir.pointer_cast(%c101120_i64) : memref<64x128xf16, #hivm.address_space<ub>>
          hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
          %cast_72 = memref.cast %106 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          %cast_74 = memref.cast %107 : memref<64x128xf16, #hivm.address_space<ub>> to memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
          func.call @flagos_cast_score_nd_s8(%score_dst, %cast_72) : (memref<?xi8, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
          hivm.hir.pipe_barrier[<PIPE_V>]
          func.call @flagos_mul_nd_qscale(%cast_72, %cast_74, %shared_q_scale) : (memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          %109 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_76 = memref.collapse_shape %107 [[0, 1]] : memref<64x128xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>
          %collapse_shape_77 = memref.collapse_shape %109 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %cast_78 = memref.cast %collapse_shape_76 : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_79 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vcast_half_to_float_1d_with_mode(%cast_78, %cast_79, %c0_i32) : (memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, i32) -> ()
          hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
          %110 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
          %collapse_shape_80 = memref.collapse_shape %110 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
          hivm.hir.pipe_barrier[<PIPE_V>]
          %111 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
          %cast_81 = memref.cast %collapse_shape_77 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_82 = memref.cast %collapse_shape_80 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          %cast_83 = memref.cast %111 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
          func.call @vexp_1d_float(%cast_81, %cast_82, %cast_83) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
          scf.if %mask_right {
            hivm.hir.pipe_barrier[<PIPE_V>]
            func.call @flagos_mask_causal_weights(%c119552_i64, %visible_right) : (i64, i32) -> ()
          }
          scf.yield %110 : memref<64x128xf32, #hivm.address_space<ub>>
        } else {
          scf.yield %8 : memref<64x128xf32, #hivm.address_space<ub>>
        }
        %93 = hivm.hir.pointer_cast(%c152320_i64) : memref<65x128xbf16, #hivm.address_space<ub>>
        %collapse_shape_42 = memref.collapse_shape %92 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %collapse_shape_43 = memref.collapse_shape %93 [[0, 1]] : memref<65x128xbf16, #hivm.address_space<ub>> into memref<8320xbf16, #hivm.address_space<ub>>
        hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_44 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_45 = memref.cast %collapse_shape_43 : memref<8320xbf16, #hivm.address_space<ub>> to memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @flagos_cast_probability_nz(%cast_44, %cast_45) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
        hivm.hir.pipe_barrier[<PIPE_MTE3>]
        %cast_52 = memref.cast %93 : memref<65x128xbf16, #hivm.address_space<ub>> to memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %hp_true = arith.constant true
        %hp_skip = arith.andi %hp_cut, %is_tail : i1
        %hp_store = arith.xori %hp_skip, %hp_true : i1
        scf.if %hp_store {
          func.call @flagos_store_probability_nz(%cast_52, %packed_prob_view, %49, %c1_i32) : (memref<?x?xbf16, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xbf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, i32, i32) -> ()
        }
        hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
        %99 = hivm.hir.pointer_cast(%c119552_i64) : memref<64x128xf32, #hivm.address_space<ub>>
        %collapse_shape_54 = memref.collapse_shape %99 [[0, 1]] : memref<64x128xf32, #hivm.address_space<ub>> into memref<8192xf32, #hivm.address_space<ub>>
        %100 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
        %cast_55 = memref.cast %collapse_shape_30 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_56 = memref.cast %collapse_shape_42 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_57 = memref.cast %collapse_shape_54 : memref<8192xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_58 = memref.cast %100 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @vadd_1d_float(%cast_55, %cast_56, %cast_57, %cast_58) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        %101 = hivm.hir.pointer_cast(%c168960_i64) : memref<64x1xf32, #hivm.address_space<ub>>
        %102 = hivm.hir.pointer_cast(%c169216_i64) : memref<4096xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        %cast_59 = memref.cast %99 : memref<64x128xf32, #hivm.address_space<ub>> to memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %cast_60 = memref.cast %101 : memref<64x1xf32, #hivm.address_space<ub>> to memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
        %cast_61 = memref.cast %102 : memref<4096xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @enablevc_reduce_sum_ar_float(%cast_59, %cast_60, %cast_61, %cst_2) : (memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, f32) -> ()
        %collapse_shape_62 = memref.collapse_shape %101 [[0, 1]] : memref<64x1xf32, #hivm.address_space<ub>> into memref<64xf32, #hivm.address_space<ub>>
        %103 = hivm.hir.pointer_cast(%c185600_i64) : memref<64xf32, #hivm.address_space<ub>>
        hivm.hir.pipe_barrier[<PIPE_V>]
        %104 = hivm.hir.pointer_cast(%c0_i64) : memref<0xf32, #hivm.address_space<ub>>
        %cast_63 = memref.cast %arg21 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_64 = memref.cast %collapse_shape_62 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_65 = memref.cast %103 : memref<64xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        %cast_66 = memref.cast %104 : memref<0xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>
        func.call @vadd_1d_float(%cast_63, %cast_64, %cast_65, %cast_66) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<ub>>) -> ()
        scf.if %64 {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c8_i64 ffts_base_addr = %arg0
        } else {
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %c11_i64 ffts_base_addr = %arg0
        }
        scf.yield %103 : memref<64xf32, #hivm.address_space<ub>>
      }
      scf.yield %pagefast_masked : memref<64xf32, #hivm.address_space<ub>>
    }
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID1>]
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID0>]
    hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID1>]
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    %prefill_pv_ready = arith.constant 9 : i64
    %ep_active = arith.cmpi sgt, %42, %c0_i32 : i32
    scf.if %ep_active {
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %prefill_pv_ready
    }
    %ep_kv_heads_per_group = arith.constant 4 : i32
    %ep_kv_head = arith.divsi %qscale_group, %ep_kv_heads_per_group : i32
    %ep_scale_slot = arith.addi %ep_kv_head, %c128_i32 : i32
    %ep_scale_index = arith.index_cast %ep_scale_slot : i32 to index
    %ep_scale_mem = memref.reinterpret_cast %arg8 to offset: [%ep_scale_index], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_scale_bits = memref.load %ep_scale_mem[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_value_scale = arith.bitcast %ep_scale_bits : i32 to f32
    %ep_first_slot = arith.constant 130 : index
    %ep_first_mem = memref.reinterpret_cast %arg8 to offset: [%ep_first_slot], sizes: [1], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_first_page = memref.load %ep_first_mem[%c0] {markDCacheInvalidatePatternVisited = 0 : i32} : memref<1xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_first_key = arith.muli %ep_first_page, %c128_i32 : i32
    %ep_visible_end = arith.addi %39, %c64_i32 : i32
    %ep_has_key = arith.cmpi slt, %ep_first_key, %ep_visible_end : i32
    %ep_has_key_int = arith.extui %ep_has_key : i1 to i32
    %ep_active_int = arith.extui %ep_active : i1 to i32
    %ep_task_row = arith.index_cast %51 : index to i64
    %ep_task_pv = arith.muli %ep_task_row, %c128_i64 : i64
    %ep_pair_words = arith.constant 4096 : i64
    %ep_half_pv = arith.muli %47, %ep_pair_words : i64
    %ep_source = arith.addi %ep_task_pv, %ep_half_pv : i64
    %ep_first_out = arith.addi %qscale_elements, %qscale_first_head : i32
    %ep_out_elem = arith.muli %ep_first_out, %c128_i32 : i32
    %ep_out = arith.divsi %ep_out_elem, %c2_i32 : i32
    %ep_flag_task_stride = arith.constant 32 : i64
    %ep_flag_sub_stride = arith.constant 16 : i64
    %ep_flag_start = arith.muli %13, %ep_flag_task_stride : i64
    %ep_flag_sub = arith.muli %47, %ep_flag_sub_stride : i64
    %ep_flag = arith.addi %ep_flag_start, %ep_flag_sub : i64
    %ep_num_idx = arith.index_cast %ep_source : i64 to index
    %ep_num_view = memref.reinterpret_cast %arg15 to offset: [%ep_num_idx], sizes: [8192], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<8192xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_num_dyn = memref.cast %ep_num_view : memref<8192xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    %ep_output_idx = arith.index_cast %ep_out : i32 to index
    %ep_output_view = memref.reinterpret_cast %arg13 to offset: [%ep_output_idx], sizes: [31872], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<31872xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_output_dyn = memref.cast %ep_output_view : memref<31872xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    %ep_flags_idx = arith.index_cast %ep_flag : i64 to index
    %ep_flags_view = memref.reinterpret_cast %arg14 to offset: [%ep_flags_idx], sizes: [16], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %ep_flags_dyn = memref.cast %ep_flags_view : memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> to memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    func.call @flagos_prefill_epilogue(%ep_num_dyn, %ep_output_dyn, %ep_flags_dyn, %c185600_i64, %ep_value_scale, %ep_has_key_int, %ep_active_int) : (memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, i64, f32, i32, i32) -> ()
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE2>, <EVENT_ID6>]
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    }
    return
  }
}
