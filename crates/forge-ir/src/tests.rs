use crate::builder::*;
use crate::parse::parse_module;
use crate::print::module_to_string;
use crate::verify::verify_module;
use crate::*;

const SAMPLE: &str = r#"
decl @ext(i64, i32 sext) -> i64 import
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00abc" reloc 0 @ext+4
func @sum(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iadd v4, v3
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  store aligned v6, v1+8
  v9 = load.i64 notrap aligned v1-8
  jump block1(v8, v6)
block3:
  v10 = stack_addr ss0+8
  v11 = symbol_addr @tbl
  v12 = trunc.i32 v4
  v13 = call @ext(v4, v12)
  v14, v15 = uadd_overflow v13, v4
  switch v15, block4 [0: block5, 1: block4]
block4:
  return v14
block5: cold
  trap 3
}
"#;

#[test]
fn parse_print_roundtrip() {
    let m = parse_module(SAMPLE).unwrap();
    verify_module(&m).unwrap();
    let s1 = module_to_string(&m);
    let m2 = parse_module(&s1).unwrap_or_else(|e| panic!("{e}\n{s1}"));
    verify_module(&m2).unwrap();
    let s2 = module_to_string(&m2);
    assert_eq!(s1, s2);
}

/// The example at the top of [`crate::print`] is the text format users
/// copy: it must parse, verify, and be what the printer writes. Read from
/// the source so it cannot go stale.
#[test]
fn the_documented_text_example_is_valid_ir() {
    let source = include_str!("print.rs");
    let mut example = String::new();
    let mut inside = false;
    for line in source.lines() {
        let Some(doc) = line.strip_prefix("//!") else { continue };
        if doc.trim_start().starts_with("```") {
            if inside {
                break;
            }
            inside = true;
            continue;
        }
        if inside {
            example.push_str(doc.strip_prefix(' ').unwrap_or(doc));
            example.push('\n');
        }
    }
    let m = parse_module(&example).unwrap_or_else(|e| panic!("the documented example does not parse: {e}\n{example}"));
    verify_module(&m).unwrap();
    assert_eq!(module_to_string(&m), example);
}

#[test]
fn ssa_builder_loop() {
    // sum = 0; i = 0; while i < n { sum += i; i += 1 } return sum
    let mut f = Function::new("loop", Signature::new(&[Type::I64], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let header = b.create_block();
    let body = b.create_block();
    let exit = b.create_block();
    let n = b.append_block_param(entry, Type::I64);
    let sum = b.declare_var(Type::I64);
    let i = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let z = b.iconst(Type::I64, 0);
    b.def_var(sum, z);
    b.def_var(i, z);
    b.jump(header, &[]);
    b.switch_to_block(header);
    let iv = b.use_var(i);
    let c = b.icmp(IntCC::Ult, iv, n);
    b.brif(c, body, &[], exit, &[]);
    b.switch_to_block(body);
    b.seal_block(body);
    let s = b.use_var(sum);
    let iv = b.use_var(i);
    let s2 = b.iadd(s, iv);
    let one = b.iconst(Type::I64, 1);
    let i2 = b.iadd(iv, one);
    b.def_var(sum, s2);
    b.def_var(i, i2);
    b.jump(header, &[]);
    b.seal_block(header);
    b.switch_to_block(exit);
    b.seal_block(exit);
    let s = b.use_var(sum);
    b.ret(&[s]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap_or_else(|e| panic!("{e}\n{f}"));
    // header gets exactly two params (sum, i)
    assert_eq!(f.block_params(header).len(), 2, "{f}");
}

#[test]
fn repeated_switch_edges_keep_their_own_ssa_arguments() {
    let mut f = Function::new("switch_args", Signature::new(&[Type::I64], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let [entry, switch, other, join, single] = std::array::from_fn(|_| b.create_block());
    let input = b.append_block_param(entry, Type::I64);
    let common = b.declare_var(Type::I64);
    let varying = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    b.def_var(common, input);
    b.brif(input, switch, &[], other, &[]);
    b.switch_to_block(switch);
    b.seal_block(switch);
    let first = b.iconst(Type::I64, 7);
    b.def_var(varying, first);
    let cases: Vec<_> = (0..128).map(|i| (i, if i % 2 == 0 { join } else { single })).collect();
    b.switch(input, &cases, join);
    b.switch_to_block(other);
    b.seal_block(other);
    let second = b.iconst(Type::I64, 11);
    b.def_var(varying, second);
    b.jump(join, &[]);
    b.switch_to_block(single);
    b.seal_block(single);
    assert_eq!(b.use_var(varying), first);
    b.ret(&[first]);
    b.switch_to_block(join);
    let x = b.use_var(common);
    let y = b.use_var(varying);
    let sum = b.iadd(x, y);
    b.ret(&[sum]);
    b.finalize();

    assert_eq!(f.block_params(join), &[y]);
    f.for_each_dest(f.terminator(switch).unwrap(), |edge| {
        assert_eq!(f.list(edge.args), if edge.block == join { std::slice::from_ref(&first) } else { &[] });
    });
    f.for_each_dest(f.terminator(other).unwrap(), |edge| assert_eq!(f.list(edge.args), &[second]));
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn alias_chains_rewrite_fixed_and_pooled_operands_without_changing_definitions() {
    let mut f = Function::default();
    let chain: Vec<_> = (0..4096).map(|i| {
        let inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: i }, &[Type::I64]);
        f.first_result(inst)
    }).collect();
    for pair in chain.windows(2) {
        f.replace_uses(pair[0], pair[1]);
    }
    let args = f.make_list(&[chain[1], chain[0]]);
    let call = f.make_inst(InstData::CallIndirect { sig: SigRef(0), callee: chain[0], args }, &[]);
    let dest = BlockCall { block: Block(0), args };
    let branch = f.make_inst(InstData::Brif { cond: chain[2], then_dest: dest, else_dest: dest }, &[]);
    f.resolve_all_aliases();
    let root = *chain.last().unwrap();
    assert_eq!(f.inst_args(call).as_slice(), &[root; 3]);
    assert_eq!(f.inst_args(branch).as_slice(), &[root; 5]);
    assert_eq!(f.values[chain[0].index()].def, ValueDef::Alias(chain[1]));
}

#[test]
fn dominators_and_loops() {
    let m = parse_module(SAMPLE).unwrap();
    let f = m.defined_funcs().next().unwrap().1;
    let cfg = analysis::Cfg::compute(f);
    let dt = analysis::DomTree::compute(f, &cfg);
    let li = analysis::LoopInfo::compute(f, &cfg, &dt);
    assert_eq!(li.loops.len(), 1);
    assert_eq!(li.loops[0].blocks.len(), 2);
    let b = |n| f.layout[n];
    assert!(dt.dominates(b(0), b(3)));
    assert!(dt.dominates(b(1), b(2)));
    assert!(!dt.dominates(b(2), b(3)));
}

#[test]
fn parse_errors_keep_source_lines_and_literals_across_chunks() {
    let prefix = format!(";{}\n", "x".repeat(2 << 20));
    let bad = format!("{prefix}func @f() export {{\nblock0:\n  trap 0 42\n}}\n");
    let err = parse_module(&bad).err().unwrap();
    assert_eq!((err.line, err.msg.as_str()), (4, "trailing tokens after trap: Some(Int(42))"));
    let err = parse_module("func @f() export {\nblock0:\n  trap 0\n").err().unwrap();
    assert_eq!((err.line, err.msg.as_str()), (0, "unterminated function"));
}

#[test]
fn quoted_data_reports_missing_end_and_counts_lines() {
    let src = "data @s local rodata align 1 = \"first\nsecond";
    let err = parse_module(src).unwrap_err();
    assert_eq!((err.line, err.msg.as_str()), (2, "unterminated string"));
    let err = parse_module(&format!("{src}\"\nunknown")).unwrap_err();
    assert_eq!(err.line, 3);
}

#[test]
fn parse_forward_reference_types() {
    // v9 is used (in block1) before it is defined (in block2): the inferred
    // result types must still come from the real operand types.
    let src = r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  jump block2
block1:
  v5 = iadd v9, v9
  v6 = select v0, v9, v5
  return v6
block2:
  v9 = iconst.i32 -1
  jump block1
}
"#;
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
    let f = m.defined_funcs().next().unwrap().1;
    assert!(f.insts.iter().any(|i| matches!(i, InstData::Iconst { ty: Type::I32, imm: 0xffff_ffff })));
}

#[test]
fn numbered_ssa_names_remain_distinct_from_sparse_and_named_values() {
    let src = "func @f(i64, i64) -> i64 export {\nblock0(v1: i64, v01: i64):\n  v999999999999999999999 = isub v1, v01\n  return v999999999999999999999\n}\n";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let printed = m.to_string();
    assert!(printed.contains("isub v0, v1"));
    assert!(parse_module(&src.replace("v01: i64", "v1: i64")).unwrap_err().msg.contains("defined twice"));
}

#[test]
fn merge_modules_links_like_a_linker() {
    use crate::parse::parse_module;
    let a = parse_module(
        r#"
decl @g(i64) -> i64 import
data @k local rodata align 1 = "a"
func @h(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @_Rdup(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = call @g(v0)
  v2 = call @h(v1)
  v3 = call @_Rdup(v2)
  v4 = symbol_addr @k
  return v3
}
"#,
    )
    .unwrap();
    let b = parse_module(
        r#"
data @k local rodata align 1 = "b"
func @h(i64) -> i64 local {
block0(v0: i64):
  v1 = iconst.i64 1
  v2 = iadd v0, v1
  return v2
}
func @_Rdup(i64) -> i64 local {
block0(v0: i64):
  return v0
}
func @g(i64) -> i64 hidden {
block0(v0: i64):
  v1 = call @h(v0)
  v2 = call @_Rdup(v1)
  v3 = symbol_addr @k
  return v2
}
"#,
    )
    .unwrap();
    let m = crate::merge_modules(vec![a, b]);
    crate::verify::verify_module(&m).unwrap();
    let defined: Vec<&str> = m.defined_funcs().map(|(id, _)| m.decls.func(id).name.as_str()).collect();
    // One `g` (import resolved), two distinct `h`, one `_Rdup`.
    assert_eq!(defined.iter().filter(|n| **n == "g").count(), 1, "{defined:?}");
    assert_eq!(defined.iter().filter(|n| n.starts_with("h")).count(), 2, "{defined:?}");
    assert_eq!(defined.iter().filter(|n| n.starts_with("_Rdup")).count(), 1, "{defined:?}");
    assert_eq!(m.decls.func(m.decls.func_by_name("g").unwrap()).linkage, Linkage::Hidden);
    assert_eq!(m.decls.datas.len(), 2);
    let text = m.to_string();
    // `g` calls its own module's `h` (the renamed one), `f` the first one.
    let g = &text[text.find("func @g").unwrap()..];
    assert!(g.contains("call @h.m1"), "{text}");
    assert!(g.contains("symbol_addr @k.m1"), "{text}");
}

#[test]
fn merge_identical_consts_keeps_one_copy() {
    use crate::parse::parse_module;
    // Three codegen units with their own copies of a table of slices, as the
    // frontend emits them.
    let unit = |f: &str, other: &str| {
        parse_module(&format!(
            r#"
data @__forge_alloc.0 local rodata align 4 = "abcd"
data @__forge_alloc.1 local rodata align 4 = "{other}"
data @__forge_alloc.2 local rodata align 8 = "\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0 reloc 16 @__forge_alloc.1+2
data @__forge_alloc.3 local data align 4 = "abcd"
data @named.{f} local rodata align 4 = "abcd"
func @{f}(i64) -> i64 export {{
block0(v0: i64):
  v1 = symbol_addr @__forge_alloc.2
  v2 = symbol_addr @__forge_alloc.3
  v3 = symbol_addr @named.{f}
  v4 = symbol_addr @__forge_alloc.1
  return v1
}}
"#
        ))
        .unwrap()
    };
    let mut m = crate::merge_modules(vec![unit("f", "wxyz"), unit("g", "wxyz"), unit("h", "wxyZ")]);
    assert_eq!(m.decls.datas.len(), 15);
    // `f` and `g`: the slices merge, then the tables. `h`: its second slice
    // differs, so only its first slice merges. Writable and named data stay.
    assert_eq!(crate::merge_identical_consts(&mut m), 4);
    crate::verify::verify_module(&m).unwrap();
    assert_eq!(m.decls.datas.len(), 11);
    assert_eq!(crate::merge_identical_consts(&mut m), 0);
    let text = m.to_string();
    let body = |n: &str| {
        let s = &text[text.find(&format!("func @{n}(")).unwrap()..];
        s[..s.find("\n}").unwrap()].to_string()
    };
    assert!(body("f").contains("v1 = symbol_addr @__forge_alloc.2\n"), "{text}");
    assert!(body("g").contains("v1 = symbol_addr @__forge_alloc.2\n"), "{text}");
    assert!(body("g").contains("v4 = symbol_addr @__forge_alloc.1\n"), "{text}");
    assert!(body("g").contains("v2 = symbol_addr @__forge_alloc.3.m1\n"), "{text}");
    assert!(body("g").contains("v3 = symbol_addr @named.g\n"), "{text}");
    assert!(body("h").contains("v1 = symbol_addr @__forge_alloc.2.m2\n"), "{text}");
    assert!(body("h").contains("v4 = symbol_addr @__forge_alloc.1.m2\n"), "{text}");
    // The table of `h` points to the shared first slice and its own second.
    let t = m.decls.data_by_name("__forge_alloc.2.m2").unwrap();
    let d = &m.decls.datas[t.index()];
    assert_eq!(d.relocs[0].target, Symbol::Data(m.decls.data_by_name("__forge_alloc.0").unwrap()));
    assert_eq!(d.relocs[1].target, Symbol::Data(m.decls.data_by_name("__forge_alloc.1.m2").unwrap()));
    assert_eq!(d.relocs[1].addend, 2);
}

#[test]
fn merge_identical_consts_keeps_used_roots() {
    let mut m = parse_module(
        r#"
data @__forge_alloc.0 local rodata align 4 = "abcd"
data @__forge_alloc.1 local rodata align 4 = "abcd" used
data @__forge_alloc.2 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.0
data @__forge_alloc.3 local rodata align 8 = "\00\00\00\00\00\00\00\00" reloc 0 @__forge_alloc.1 used
"#,
    )
    .unwrap();
    // The plain copies merge first, making the tables identical in turn.
    // Both survivors inherit the retention request of their removed copy.
    assert_eq!(crate::merge_identical_consts(&mut m), 2);
    assert_eq!(m.decls.datas.len(), 2);
    assert!(m.decls.datas.iter().all(|d| d.used && d.is_root()), "{m}");
}

/// Debug info goes through the text (a library's module for the
/// whole-program mode) and through `merge_modules`: one table of files
/// (the ones kept functions name), locations renumbered.
#[test]
fn debug_info_round_trip_and_merge() {
    let unit = |dir: &str, f: &str, files: &[&str], file: u32| {
        let dfiles: String = files.iter().map(|n| format!("dfile \"{n}\"\n")).collect();
        let (l1, l2) = (format!("{file} 7 5"), format!("{file} 9 0"));
        format!(
            "debug \"forge\" \"{f}\" \"{dir}\"\n{dfiles}dfunc @{f} \"m::{f}\" {file} 6\ndfunc @dead_{f} \"m::dead\" 0 1\n\
             decl @dead_{f}(i64) -> i64 import\n\n\
             func @{f}(i64) -> i64 export {{\nblock0(v0: i64):\n  loc {l1}\n  v1 = iconst.i64 1\n  v2 = iadd v0, v1\n  loc {l2}\n  return v2\n}}\n"
        )
    };
    let ta = unit("/a", "f", &["unused.rs", "src/lib.rs"], 1);
    let a = parse_module(&ta).unwrap();
    assert_eq!(module_to_string(&a), ta);
    let f = a.body(a.decls.func_by_name("f").unwrap()).unwrap();
    assert_eq!(f.locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>(), [(1, 7, 5), (1, 7, 5), (1, 9, 0)]);
    let (dir, abs) = if cfg!(windows) { ("C:/work/b", "D:/src/x.rs") } else { ("/b", "/abs/x.rs") };
    let b = parse_module(&unit(dir, "g", &["src/lib.rs", abs], 1)).unwrap();
    let c = parse_module(&unit("/a", "h", &["src/lib.rs"], 0)).unwrap();
    let m = crate::merge_modules(vec![a, b, c]);
    let d = m.decls.debug.as_ref().unwrap();
    assert_eq!((d.name.as_str(), d.comp_dir.as_str()), ("f", "/a"));
    // `unused.rs` and `dead`'s file are not named by a kept function;
    // `h`'s file is `f`'s.
    assert_eq!(d.files, ["src/lib.rs", abs]);
    let lines = |name: &str| {
        let id = m.decls.func_by_name(name).unwrap();
        let df = d.funcs.iter().find(|x| x.func == id).unwrap();
        (df.file, df.line, m.body(id).unwrap().locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>())
    };
    assert_eq!(lines("f"), (0, 6, vec![(0, 7, 5), (0, 7, 5), (0, 9, 0)]));
    assert_eq!(lines("g"), (1, 6, vec![(1, 7, 5), (1, 7, 5), (1, 9, 0)]));
    assert_eq!(lines("h"), (0, 6, vec![(0, 7, 5), (0, 7, 5), (0, 9, 0)]));
    assert_eq!(d.funcs.len(), 3);
    // Without debug info nothing is printed.
    assert!(!module_to_string(&parse_module(SAMPLE).unwrap()).contains("\n  loc "));
}

/// A duplicate that supersedes a weak definition changes the symbol: with a
/// body of its own it replaces the debug entry, without one the earlier body
/// (and its entry) stays.
#[test]
fn merge_supersedes_debug_entries_only_with_a_body() {
    let weak = |line: u32| {
        parse_module(&format!(
            "debug \"forge\" \"unit\" \"/a\"\ndfile \"lib.rs\"\ndfunc @f \"m::f\" 0 {line}\n\n\
             func @f() -> i64 weak {{\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}}\n"
        ))
        .unwrap()
    };
    let strong = parse_module("decl @f() -> i64 export\n").unwrap();
    let m = crate::merge_modules(vec![weak(6), strong]);
    let id = m.decls.func_by_name("f").unwrap();
    assert_eq!(m.decls.func(id).linkage, Linkage::Export);
    assert!(m.body(id).is_some(), "the weak body stays");
    let d = m.decls.debug.as_ref().unwrap();
    let entry = d.funcs.iter().find(|df| df.func == id).expect("the entry of the staying body");
    assert_eq!(entry.line, 6);
    // With a body, the new definition prevails and so does its entry.
    let strong = parse_module(
        "debug \"forge\" \"unit\" \"/b\"\ndfile \"b.rs\"\ndfunc @f \"m::f\" 0 9\n\n\
         func @f() -> i64 export {\nblock0:\n  v0 = iconst.i64 2\n  return v0\n}\n",
    )
    .unwrap();
    let m = crate::merge_modules(vec![weak(6), strong]);
    let id = m.decls.func_by_name("f").unwrap();
    let entries: Vec<_> = m.decls.debug.as_ref().unwrap().funcs.iter().filter(|df| df.func == id).collect();
    assert_eq!(entries.len(), 1, "one entry for the prevailing body");
    assert_eq!(entries[0].line, 9);
}

#[test]
fn weak_symbol_resolution_is_order_independent() {
    let declaration = |linkage: Linkage, value: u8| {
        let mut m = Module::new();
        let f = m.declare_func("f", Signature::new(&[], &[Type::I64]), linkage);
        let d = m.declare_data("d", linkage, DataKind::ReadOnly);
        if linkage.is_definition() {
            let mut body = Function::new("f", m.decls.func(f).sig.clone());
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut body, &mut ssa);
            let entry = b.create_block();
            b.switch_to_block(entry);
            b.seal_block(entry);
            let v = b.iconst(Type::I64, value.into());
            b.ret(&[v]);
            b.finalize();
            m.define_func(f, body);
            m.decls.define_data(d, 1, vec![value], vec![]);
        }
        m
    };
    use Linkage::{Export, Import, Weak, WeakImport};
    for (lower, higher) in [(WeakImport, Import), (WeakImport, Weak), (WeakImport, Export), (Import, Weak), (Weak, Export)] {
        for reverse in [false, true] {
            let mut mods = vec![declaration(lower, 1), declaration(higher, 2)];
            if reverse {
                mods.reverse();
            }
            let m = merge_modules(mods);
            let f = m.decls.func_by_name("f").unwrap();
            let d = m.decls.data(m.decls.data_by_name("d").unwrap());
            assert_eq!((m.decls.func(f).linkage, d.linkage), (higher, higher));
            if higher.is_definition() {
                assert_eq!(d.bytes, [2]);
                assert!(m.body(f).unwrap().insts.iter().any(|i| matches!(i, InstData::Iconst { imm: 2, .. })));
            } else {
                assert!(m.body(f).is_none() && d.bytes.is_empty());
            }
        }
    }
}

#[test]
fn variadic_signature_with_no_optional_arguments_round_trips() {
    for text in ["(...)", "(f64, i32, ...)"] {
        let src = format!("decl @c_variadic{text} import\n");
        let module = parse_module(&src).unwrap();
        let sig = &module.decls.funcs[0].sig;
        assert_eq!(sig.variadic_from, Some(sig.params.len() as u16));
        assert_eq!(crate::print::sig_to_string(sig), text);
    }
}

#[test]
fn composite_parameter_layout_survives_text_serialization() {
    let text = "(f32 aggregate 3 4, f32, f32, i64 aggregate 2 8, i64)";
    let module = parse_module(&format!("decl @c{text} import\n")).unwrap();
    assert_eq!(crate::print::sig_to_string(&module.decls.funcs[0].sig), text);
    // A two-f16 HFA has a 2-byte stride (what the AArch64 ABI accepts for it).
    let text = "(f16 aggregate 2 2, f16)";
    let module = parse_module(&format!("decl @c{text} import\n")).unwrap();
    assert_eq!(crate::print::sig_to_string(&module.decls.funcs[0].sig), text);
    assert!(parse_module("decl @c(f16 aggregate 2 3) import\n").is_err());
}

/// Text written before columns: `loc` and one number, the file index (14
/// bits) and the line (18 bits). It is the same file and line today.
#[test]
fn legacy_text_locations_are_converted() {
    let old = |file: u32, line: u32| file << 18 | line;
    let src = format!(
        "debug \"forge\" \"unit\" \"/src\"\ndfile \"a.rs\"\ndfile \"b.rs\"\ndfunc @f \"m::f\" 1 6\n\n\
         func @f(i64) -> i64 export {{\nblock0(v0: i64):\n  loc {}\n  v1 = iconst.i64 1\n  loc {}\n  v2 = iadd v0, v1\n  loc 0\n  v3 = iadd v2, v1\n  loc {}\n  return v3\n}}\n",
        old(1, 7), old(0, 200_000), old(16_383, 262_143),
    );
    let m = parse_module(&src).unwrap();
    let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
    assert_eq!(f.locs.iter().map(|&l| unpack_loc(l)).collect::<Vec<_>>(), [(1, 7, 0), (0, 200_000, 0), (0, 0, 0), (16_383, 262_143, 0)]);
    assert_eq!(legacy_loc(old(1, 7)), pack_loc(1, 7, 0));
    // It is written with columns, and read back unchanged.
    let text = module_to_string(&m);
    assert!(text.contains("\n  loc 1 7 0\n") && text.contains("\n  loc 0 200000 0\n") && text.contains("\n  loc 0\n"), "{text}");
    let again = parse_module(&text).unwrap();
    assert_eq!(again.body(again.decls.func_by_name("f").unwrap()).unwrap().locs, f.locs);
    // No location of either format.
    for bad in ["loc 4294967296", "loc 268435456 1 1", "loc 1 16777216 1", "loc 1 1 4096", "loc 1 1"] {
        assert!(parse_module(&src.replacen(&format!("loc {}", old(1, 7)), bad, 1)).is_err(), "{bad}");
    }
}

#[test]
fn rejects_mixed_pointer_widths_when_merging_and_decoding() {
    let source = "func @f() export {\nblock0:\n  return\n}\n";
    let narrow = parse_module(&format!("ptr32\n{source}")).unwrap();
    let wide = parse_module(source).unwrap();
    for parts in [vec![narrow.clone(), wide.clone()], vec![wide.clone(), narrow.clone()]] {
        assert!(crate::try_merge_modules(parts).unwrap_err().contains("pointer widths"));
    }
    assert!(crate::try_merge_modules(vec![narrow.clone()]).unwrap().decls.ptr_32);
    let mut broken = narrow;
    broken.bodies[0].as_mut().unwrap().ptr_32 = false;
    assert!(crate::try_merge_modules(vec![broken.clone()]).unwrap_err().contains("pointer widths"));
    let payload = crate::sidecar::encode_wire_module(&broken).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap_err().to_string().contains("pointer widths"));

    let legacy = crate::sidecar::encode_binary_module(&wide).unwrap();
    let legacy = crate::sidecar::decode_binary_module(&legacy).unwrap();
    assert!(!legacy.decls.ptr_32);
    assert!(!legacy.bodies[0].as_ref().unwrap().ptr_32);
}

#[test]
fn data_section_survives_text_wire_and_merge() {
    let source = concat!(
        "data @a export data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" section \"__DATA,__col,regular,no_dead_strip\"\n",
        "data @b export bss align 8 zero 16 section \"my_registry\"\n",
        "data @c export data align 8 = \"\\01\\00\\00\\00\\00\\00\\00\\00\"\n",
    );
    let m = parse_module(source).unwrap();
    let section = |m: &crate::Module, n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).section.clone();
    assert_eq!(section(&m, "a").as_deref(), Some("__DATA,__col,regular,no_dead_strip"));
    assert_eq!(section(&m, "b").as_deref(), Some("my_registry"));
    assert_eq!(section(&m, "c"), None);
    assert_eq!(module_to_string(&parse_module(&module_to_string(&m)).unwrap()), module_to_string(&m));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let back = crate::sidecar::decode_wire_module(&payload).unwrap();
    for n in ["a", "b", "c"] {
        assert_eq!(section(&back, n), section(&m, n), "{n}");
    }
    let merged = crate::try_merge_modules(vec![parse_module("data @a import data align 8 zero 8\n").unwrap(), m.clone()]).unwrap();
    assert_eq!(section(&merged, "a").as_deref(), Some("__DATA,__col,regular,no_dead_strip"));
}

#[test]
fn used_data_survives_text_wire_and_merge() {
    let source = concat!(
        "data @a export rodata align 1 = \"a\" used\n",
        "data @b local rodata align 1 = \"b\"\n",
    );
    let m = parse_module(source).unwrap();
    let used = |m: &crate::Module, n: &str| m.decls.data(m.decls.data_by_name(n).unwrap()).used;
    assert!(used(&m, "a") && !used(&m, "b"));
    assert!(m.decls.data(m.decls.data_by_name("a").unwrap()).is_root());
    assert!(!m.decls.data(m.decls.data_by_name("b").unwrap()).is_root());

    let printed = module_to_string(&m);
    assert!(printed.contains("= \"a\" used\n"), "{printed}");
    let text = parse_module(&printed).unwrap();
    assert!(used(&text, "a") && !used(&text, "b"));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let wire = crate::sidecar::decode_wire_module(&payload).unwrap();
    assert!(used(&wire, "a") && !used(&wire, "b"));
    let imported = parse_module("data @a import rodata align 1 = \"\0\"\n").unwrap();
    let merged = crate::try_merge_modules(vec![imported, m.clone()]).unwrap();
    assert!(used(&merged, "a"));
    assert!(crate::sidecar::encode_binary_module(&m).unwrap_err().to_string().contains("used statics"));
}

#[test]
fn wasm_simd_survives_text_wire_merge_and_cache_keys() {
    let source = "ptr32\nwasm_simd\nfunc @f() export {\nblock0:\n  return\n}\n";
    let m = parse_module(source).unwrap();
    assert!(m.decls.wasm_simd);
    assert!(module_to_string(&m).starts_with("ptr32\nwasm_simd\n"));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_simd);
    let scalar = parse_module(&source.replace("wasm_simd\n", "")).unwrap();
    let payload = crate::sidecar::encode_wire_module(&scalar).unwrap();
    assert!(!crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_simd);
    // The crate being compiled (first) decides for the link step.
    assert!(crate::try_merge_modules(vec![m.clone(), scalar.clone()]).unwrap().decls.wasm_simd);
    assert!(!crate::try_merge_modules(vec![scalar.clone(), m.clone()]).unwrap().decls.wasm_simd);
    // `+simd128` and `-simd128` modules never share cached results.
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&scalar));
}

#[test]
fn wasm_no_bulk_memory_survives_text_wire_merge_and_cache_keys() {
    let source = "ptr32\nwasm_no_bulk_memory\nfunc @f() export {\nblock0:\n  return\n}\n";
    let m = parse_module(source).unwrap();
    assert!(m.decls.wasm_no_bulk_memory);
    assert!(module_to_string(&m).starts_with("ptr32\nwasm_no_bulk_memory\n"));
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_no_bulk_memory);
    let bulk = parse_module(&source.replace("wasm_no_bulk_memory\n", "")).unwrap();
    let payload = crate::sidecar::encode_wire_module(&bulk).unwrap();
    assert!(!crate::sidecar::decode_wire_module(&payload).unwrap().decls.wasm_no_bulk_memory);
    assert!(crate::try_merge_modules(vec![m.clone(), bulk.clone()]).unwrap().decls.wasm_no_bulk_memory);
    assert!(!crate::try_merge_modules(vec![bulk.clone(), m.clone()]).unwrap().decls.wasm_no_bulk_memory);
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&bulk));
}

#[test]
fn wire_function_decl_rejects_reserved_flag() {
    let m = parse_module("decl @f() import\n").unwrap();
    let mut bytes = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut bytes), &m.decls.funcs[0]);
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bytes)).is_ok());
    *bytes.last_mut().unwrap() |= 0x40;
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bytes)).is_err());
}

#[test]
fn stack_protector_mode_roundtrips_through_text_and_wire() {
    use crate::StackProtector;
    for mode in StackProtector::ALL {
        let attr = if mode == StackProtector::None { String::new() } else { format!("  stack_protector {}\n", mode.name()) };
        let src = format!("func @f() -> i64 export {{\n{attr}  ss0 = slot 16 align 1\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n");
        let m = parse_module(&src).unwrap();
        crate::verify::verify_module(&m).unwrap();
        assert_eq!(m.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Text.
        let text = crate::print::module_to_string(&m);
        assert_eq!(text.contains("stack_protector"), mode != StackProtector::None, "{text}");
        let again = parse_module(&text).unwrap();
        assert_eq!(again.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Wire (`forge-lto 4`).
        let payload = crate::sidecar::encode_wire_module(&m).unwrap();
        let decoded = crate::sidecar::decode_wire_module(&payload).unwrap();
        assert_eq!(decoded.bodies[0].as_ref().unwrap().stack_protector, mode);
        // Function encoding only: the mode lives in bits 5-6 of the flags.
        let f = m.bodies[0].as_ref().unwrap();
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), f, false);
        let (g, _) = crate::wire::read_function(&mut crate::wire::Reader::new(&bytes), Some((f.name.clone(), f.sig.clone()))).unwrap();
        assert_eq!(g.stack_protector, mode);
        // The mode does not touch bit 7 (`LOCS_COLUMNS`, set only with
        // locations, and this body has none).
        assert_eq!(bytes[0] & crate::wire::LOCS_COLUMNS, 0);
        assert_eq!((bytes[0] >> 5) & 0x03, mode.bits());
    }
    assert!(parse_module("func @f() export {\n  stack_protector sometimes\nblock0:\n  return\n}\n").is_err());
}

#[test]
fn win64_call_conv_round_trips_through_text_and_wire() {
    let mut sig = Signature::new(&[Type::I64], &[Type::I32]);
    sig.call_conv = CallConv::Win64;
    assert!(crate::print::sig_to_string(&sig).contains("win64cc"));
    let mut bytes = Vec::new();
    crate::wire::write_signature(&mut crate::wire::Writer::new(&mut bytes), &sig);
    let got = crate::wire::read_signature(&mut crate::wire::Reader::new(&bytes)).unwrap();
    assert_eq!(got, sig);
}

#[test]
fn commute_float_nans_roundtrips_through_text_wire_merge_and_cache() {
    assert!(!crate::ModuleDecls::default().commute_float_nans);
    let src = "commute_float_nans\nfunc @f(f64, f64) -> f64 export {\nblock0(a: f64, b: f64):\n  c = fadd a, b\n  return c\n}\n";
    let m = parse_module(src).unwrap();
    assert!(m.decls.commute_float_nans);
    assert!(module_to_string(&m).contains("commute_float_nans\n"));
    let again = parse_module(&module_to_string(&m)).unwrap();
    assert!(again.decls.commute_float_nans);

    // Wire roundtrip (true and false).
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    assert!(crate::sidecar::decode_wire_module(&payload).unwrap().decls.commute_float_nans);

    let strict = parse_module(&src.replace("commute_float_nans\n", "")).unwrap();
    assert!(!strict.decls.commute_float_nans);
    let strict_payload = crate::sidecar::encode_wire_module(&strict).unwrap();
    assert!(!crate::sidecar::decode_wire_module(&strict_payload).unwrap().decls.commute_float_nans);

    // Reserved bits in `flags2` are rejected.
    let mut decl_bytes = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut decl_bytes), &strict.decls);
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&decl_bytes)).is_ok());
    // Last byte of an empty-home/no-debug decl is `home` len (0), preceded by `flags2`.
    let flags2_idx = decl_bytes.len() - 2;
    decl_bytes[flags2_idx] |= 0x04;
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&decl_bytes)).is_err());

    // Merge uses conservative AND for `commute_float_nans`.
    let other_strict = parse_module("func @g(f64) -> f64 export {\nblock0(a: f64):\n  return a\n}\n").unwrap();
    let other_comm = parse_module("commute_float_nans\nfunc @g(f64) -> f64 export {\nblock0(a: f64):\n  return a\n}\n").unwrap();
    assert!(!crate::try_merge_modules(vec![m.clone(), other_strict.clone()]).unwrap().decls.commute_float_nans);
    assert!(!crate::try_merge_modules(vec![other_strict.clone(), m.clone()]).unwrap().decls.commute_float_nans);
    assert!(crate::try_merge_modules(vec![m.clone(), other_comm]).unwrap().decls.commute_float_nans);
    assert!(!crate::try_merge_modules(vec![strict.clone(), other_strict]).unwrap().decls.commute_float_nans);

    // Body cache digest distinguishes strict vs RFC 3514 NaN commutativity.
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&strict));
}

#[test]
fn builder_terminates_in_unreachable_cycles_without_a_preheader() {
    // Two unreachable blocks whose only predecessors are each other, and a
    // later block that reads the variable: following single-predecessor
    // blocks used to recurse forever.
    let mut f = Function::new("cycle", Signature::new(&[], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let a = b.create_block();
    let c = b.create_block();
    let read = b.create_block();
    let exit = b.create_block();
    let v = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    let init = b.iconst(Type::I64, 5);
    b.def_var(v, init);
    b.jump(exit, &[]);
    b.switch_to_block(a);
    b.jump(c, &[]);
    b.switch_to_block(c);
    let cond = b.iconst(Type::I32, 1);
    b.brif(cond, a, &[], read, &[]);
    b.switch_to_block(read);
    let _ = b.use_var(v);
    b.jump(exit, &[]);
    b.switch_to_block(exit);
    let r = b.use_var(v);
    b.ret(&[r]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn builder_keeps_a_parameter_that_guards_its_own_result() {
    // An unreachable self-loop uses a variable before defining it: the back
    // edge passes the result around, and replacing the header parameter with
    // it would make the instruction use its own result.
    let mut f = Function::new("self_loop", Signature::new(&[], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    let loop_block = b.create_block();
    let exit = b.create_block();
    let v = b.declare_var(Type::I64);
    b.switch_to_block(entry);
    let init = b.iconst(Type::I64, 5);
    b.def_var(v, init);
    b.jump(exit, &[]);
    b.switch_to_block(loop_block);
    let x = b.use_var(v);
    let y = b.imul(x, x);
    b.def_var(v, y);
    b.jump(loop_block, &[]);
    b.switch_to_block(exit);
    let r = b.use_var(v);
    b.ret(&[r]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}

#[test]
fn target_features_roundtrip_subset_wire_merge_and_cache() {
    use crate::TargetFeatures;

    // Subset logic and canonicalization.
    let aes = TargetFeatures::new(vec!["aes".into()]).unwrap();
    let avx2_aes = TargetFeatures::new(vec!["avx2".into(), "aes".into(), "aes".into()]).unwrap();
    let avx2_vaes = TargetFeatures::new(vec!["vaes".into(), "avx2".into(), "aes".into()]).unwrap();
    let neon = TargetFeatures::new(vec!["neon".into()]).unwrap();
    assert_eq!(avx2_aes.as_slice(), &["aes", "avx2"]);
    assert!(TargetFeatures::new(vec![]).is_none());
    assert!(TargetFeatures::new(vec![String::new()]).is_none());
    assert!(aes.is_subset_of(&aes));
    assert!(aes.is_subset_of(&avx2_aes));
    assert!(avx2_aes.is_subset_of(&avx2_vaes));
    assert!(!avx2_aes.is_subset_of(&aes));
    assert!(!aes.is_subset_of(&neon));
    assert!(!neon.is_subset_of(&avx2_vaes));

    // Text parse/print roundtrip (including canonical sorting and deduplication).
    let src = r#"
decl @ext_aes(i64) -> i64 import target_features "vaes,aes,aes"
func @helper(i64) -> i64 local alwaysinline target_features "avx2, aes" {
block0(v0: i64):
  return v0
}
func @plain(i64) -> i64 export {
block0(v0: i64):
  v1 = call @helper(v0)
  return v1
}
"#;
    let m = parse_module(src).unwrap();
    crate::verify::verify_module(&m).unwrap();
    let ext = m.decls.func_by_name("ext_aes").unwrap();
    let helper = m.decls.func_by_name("helper").unwrap();
    let plain = m.decls.func_by_name("plain").unwrap();
    assert_eq!(m.decls.func(ext).target_features(), &["aes", "vaes"]);
    assert_eq!(m.decls.func(helper).target_features(), &["aes", "avx2"]);
    assert!(m.decls.func(plain).target_features().is_empty());
    assert!(!m.decls.func(helper).target_features_compatible_with(m.decls.func(plain)));
    assert!(m.decls.func(plain).target_features_compatible_with(m.decls.func(helper)));
    assert!(m.decls.func(helper).target_features_compatible_with(m.decls.func(helper)));

    let text = module_to_string(&m);
    assert!(text.contains("target_features \"aes,vaes\""), "{text}");
    assert!(text.contains("target_features \"aes,avx2\""), "{text}");
    assert_eq!(module_to_string(&parse_module(&text).unwrap()), text);

    // Reject empty or invalid feature lists in text IR.
    assert!(parse_module("decl @bad() import target_features \"\"\n").is_err());
    assert!(parse_module("decl @bad() import target_features \", ,\"\n").is_err());
    assert!(parse_module("decl @bad() import target_features \"bad feat\"\n").is_err());

    // Wire (`forge-lto 7`) roundtrip + pruning.
    let payload = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&payload).unwrap();
    assert_eq!(module_to_string(&decoded), text);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("helper").unwrap()).target_features(), &["aes", "avx2"]);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("ext_aes").unwrap()).target_features(), &["aes", "vaes"]);
    assert!(decoded.decls.func(decoded.decls.func_by_name("plain").unwrap()).target_features().is_empty());

    // Legacy `forge-lto 3` rejects target_features rather than silently dropping them.
    assert!(crate::sidecar::encode_binary_module(&m).is_err());

    // Functions without target_features leave bit 6 (`0x40`) clear.
    let mut plain_bytes = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut plain_bytes), m.decls.func(plain));
    assert_eq!(*plain_bytes.last().unwrap() & 0x40, 0);

    // Wire decoder rejects malformed `target_features` payloads (count 0, unsorted, duplicate, invalid name).
    let make_bad = |feats: &[&str]| {
        let mut bytes = plain_bytes.clone();
        *bytes.last_mut().unwrap() |= 0x40;
        let mut w = crate::wire::Writer::new(&mut bytes);
        w.len(feats.len());
        for f in feats {
            w.str(f);
        }
        bytes
    };
    for bad in [
        make_bad(&[]),
        make_bad(&["avx2", "aes"]),
        make_bad(&["aes", "aes"]),
        make_bad(&[""]),
        make_bad(&["bad feat"]),
    ] {
        assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bad)).is_err());
    }

    // `merge_modules` preserves definition target_features across Import + Export in either order.
    let caller_mod = parse_module(r#"
decl @aes_fn(i64) -> i64 import
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @aes_fn(v0)
  return v1
}
"#).unwrap();
    let callee_mod = parse_module(r#"
func @aes_fn(i64) -> i64 export target_features "aes" {
block0(v0: i64):
  return v0
}
"#).unwrap();
    for pair in [vec![caller_mod.clone(), callee_mod.clone()], vec![callee_mod, caller_mod]] {
        let merged = crate::try_merge_modules(pair).unwrap();
        let id = merged.decls.func_by_name("aes_fn").unwrap();
        assert_eq!(merged.decls.func(id).target_features(), &["aes"]);
    }

    // Body cache digest distinguishes target_features.
    let no_tf = parse_module(&src.replace(" target_features \"vaes,aes,aes\"", "").replace(" target_features \"avx2, aes\"", "")).unwrap();
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&no_tf));
}

#[test]
fn func_align_roundtrip_wire_merge_and_verify() {
    use crate::parse::parse_module;

    let src = r#"
decl @ext_aligned() import align 64
func @aligned_fn(i64) -> i64 export align 4096 {
block0(v0: i64):
  return v0
}
func @plain(i64) -> i64 local {
block0(v0: i64):
  return v0
}
"#;
    let m = parse_module(src).unwrap();
    crate::verify::verify_module(&m).unwrap();
    let ext = m.decls.func_by_name("ext_aligned").unwrap();
    let aligned = m.decls.func_by_name("aligned_fn").unwrap();
    let plain = m.decls.func_by_name("plain").unwrap();
    assert_eq!(m.decls.func(ext).align, 64);
    assert_eq!(m.decls.func(aligned).align, 4096);
    assert_eq!(m.decls.func(plain).align, 0);

    let printed = m.to_string();
    assert!(printed.contains("align 4096"), "{printed}");
    assert!(printed.contains("align 64"), "{printed}");
    assert!(!printed.contains("func @plain(i64) -> i64 local align"), "{printed}");

    // Wire (`forge-lto 7`) roundtrip preserves alignment.
    let wire = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire).unwrap();
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("aligned_fn").unwrap()).align, 4096);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("ext_aligned").unwrap()).align, 64);
    assert_eq!(decoded.decls.func(decoded.decls.func_by_name("plain").unwrap()).align, 0);

    // Legacy `forge-lto 3` rejects explicit function alignment rather than dropping it.
    assert!(crate::sidecar::encode_binary_module(&m).is_err());

    // Verifier rejects non-power-of-two and oversized alignments.
    let mut bad = m.clone();
    bad.decls.funcs[aligned.index()].align = 3;
    assert!(crate::verify::verify_module(&bad).is_err());
    bad.decls.funcs[aligned.index()].align = 1 << 30;
    assert!(crate::verify::verify_module(&bad).is_err());

    // `merge_modules` preserves alignment across Import + Export in either order.
    let caller = parse_module("decl @aligned_fn(i64) -> i64 import\n").unwrap();
    let callee = parse_module(
        "func @aligned_fn(i64) -> i64 export align 4096 {\nblock0(v0: i64):\n  return v0\n}\n",
    )
    .unwrap();
    for pair in [vec![caller.clone(), callee.clone()], vec![callee, caller]] {
        let merged = crate::try_merge_modules(pair).unwrap();
        let id = merged.decls.func_by_name("aligned_fn").unwrap();
        assert_eq!(merged.decls.func(id).align, 4096);
    }

    // Body cache digest distinguishes function alignment.
    let no_align = parse_module(&src.replace(" align 4096", "").replace(" align 64", "")).unwrap();
    let digest = |m: &crate::Module| crate::body_cache::module_digest(m, "k").unwrap();
    assert_ne!(digest(&m), digest(&no_align));
}

#[test]
fn merge_identical_consts_with_statics_redirects_anon_to_static() {
    use crate::parse::parse_module;

    let src = r#"
data @__forge_alloc.0 local rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @__forge_alloc.1 local rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @__forge_alloc.2 local rodata align 8 = "\63\00\00\00\00\00\00\00"
data @__forge_alloc.3 local rodata align 8 = "\77\00\00\00\00\00\00\00"
data @FOO hidden rodata align 8 = "\2a\00\00\00\00\00\00\00"
data @PUB export rodata align 8 = "\63\00\00\00\00\00\00\00"
data @MUT hidden data align 8 = "\77\00\00\00\00\00\00\00"
func @f() -> i64 export {
block0:
  v0 = symbol_addr @__forge_alloc.0
  v1 = symbol_addr @__forge_alloc.1
  v2 = symbol_addr @__forge_alloc.2
  v3 = symbol_addr @__forge_alloc.3
  v4 = symbol_addr @FOO
  return v0
}
"#;
    // Without statics (unoptimized): only the two identical anon constants merge.
    let mut no_stat = parse_module(src).unwrap();
    assert_eq!(crate::merge_identical_consts(&mut no_stat), 1);
    crate::verify::verify_module(&no_stat).unwrap();
    assert!(no_stat.decls.data_by_name("__forge_alloc.0").is_some());
    assert!(no_stat.decls.data_by_name("FOO").is_some());

    // With statics (optimized): both anon copies of 42 redirect to `@FOO`
    // (declared *after* them), while exported `@PUB` and writable `@MUT` are not targets.
    let mut with_stat = parse_module(src).unwrap();
    assert_eq!(crate::merge_identical_consts_with_statics(&mut with_stat), 2);
    crate::verify::verify_module(&with_stat).unwrap();
    assert!(with_stat.decls.data_by_name("__forge_alloc.0").is_none());
    assert!(with_stat.decls.data_by_name("__forge_alloc.1").is_none());
    assert!(with_stat.decls.data_by_name("__forge_alloc.2").is_some());
    assert!(with_stat.decls.data_by_name("__forge_alloc.3").is_some());
    assert!(with_stat.decls.data_by_name("FOO").is_some());
    let printed = with_stat.to_string();
    assert!(printed.contains("v0 = symbol_addr @FOO\n  v1 = symbol_addr @FOO\n"), "{printed}");
}

/// A duplicate definition whose earlier copy is only a declaration: the
/// later module's body is the only one, and must not be dropped (nor be
/// recorded as shared).
#[test]
fn merge_keeps_a_body_when_the_earlier_duplicate_has_none() {
    use crate::parse::parse_module;
    for linkage in ["export", "weak", "hidden"] {
        let decl = parse_module(&format!("decl @f() -> i64 {linkage}\n")).unwrap();
        let body = parse_module(&format!(
            "func @f() -> i64 {linkage} target_features \"avx2\" {{\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n"
        ))
        .unwrap();
        let m = crate::merge_modules(vec![decl, body]);
        let id = m.decls.func_by_name("f").unwrap();
        assert!(m.body(id).is_some(), "{linkage}: the only body was dropped");
        assert_eq!(m.decls.home[id.index()], 1, "{linkage}: home must name the body's module");
        assert_eq!(m.decls.func(id).target_features(), &["avx2"], "{linkage}: target_features must be preserved");
        crate::verify::verify_module(&m).unwrap();
    }
    // Two bodies still merge to the first, recorded as shared.
    let a = parse_module("func @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}\n").unwrap();
    let b = parse_module("func @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 2\n  return v0\n}\n").unwrap();
    let m = crate::merge_modules(vec![a, b]);
    let id = m.decls.func_by_name("f").unwrap();
    assert!(m.body(id).is_some());
    assert_eq!(m.decls.home[id.index()], crate::HOME_SHARED);
}

#[test]
fn heap_promoted_survives_the_text_format_without_pre_opt() {
    let mut decls = ModuleDecls::default();
    decls.declare_func("f", Signature::new(&[], &[]), Linkage::Local);
    for (pre_opt, heap_promoted) in [(false, 0u32), (false, 7), (true, 0), (true, 9)] {
        let mut f = Function::new("f", Signature::new(&[], &[]));
        f.pre_opt = pre_opt;
        f.heap_promoted = heap_promoted;
        let b = f.append_block();
        let t = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(b, t);
        let text = crate::print::function_to_string(&f, Some(&decls));
        let back = crate::parse::parse_function(&text, &decls).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!((back.pre_opt, back.heap_promoted), (pre_opt, heap_promoted), "{text}");
    }
}

#[test]
fn v256_types_shapes_and_text_wire_roundtrips() {
    assert_eq!(Type::V256.bits(), 256);
    assert_eq!(Type::V256.bytes(), 32);
    assert!(Type::V256.is_vector());
    assert!(Type::V256.uses_fp_regs());
    assert!(!Type::V256.is_int());
    assert!(!Type::V256.is_float());
    assert_eq!(Type::V256.name(), "v256");
    assert_eq!(Type::from_name("v256"), Some(Type::V256));
    assert_eq!(Type::V256 as usize, 9);
    const { assert!(Type::COUNT == 10) };
    const { assert!(std::mem::size_of::<InstData>() <= 32) };

    // VecShape::ALL stays 128-bit; VecShape::WIRE covers all 12 shapes.
    assert_eq!(VecShape::ALL.len(), 6);
    assert!(VecShape::ALL.iter().all(|s| !s.wide() && s.bits() == 128 && s.vec_type() == Type::V128));
    assert_eq!(VecShape::WIRE.len(), 12);

    let wide_shapes = [
        (VecShape::I8x32, "i8x32", Type::I8, 32, VecShape::I8x16, false),
        (VecShape::I16x16, "i16x16", Type::I16, 16, VecShape::I16x8, false),
        (VecShape::I32x8, "i32x8", Type::I32, 8, VecShape::I32x4, false),
        (VecShape::I64x4, "i64x4", Type::I64, 4, VecShape::I64x2, false),
        (VecShape::F32x8, "f32x8", Type::F32, 8, VecShape::F32x4, true),
        (VecShape::F64x4, "f64x4", Type::F64, 4, VecShape::F64x2, true),
    ];
    for (s, name, lane_ty, lanes, half, is_float) in wide_shapes {
        assert!(s.wide());
        assert_eq!(s.bits(), 256);
        assert_eq!(s.vec_type(), Type::V256);
        assert_eq!(s.lane_ty(), lane_ty);
        assert_eq!(s.lanes(), lanes);
        assert_eq!(s.half(), half);
        assert_eq!(s.is_float(), is_float);
        assert_eq!(s.name(), name);
        assert_eq!(VecShape::from_name(name), Some(s));
    }

    let src = r#"
func @v256_all(v256, v128, i64) -> v256 export {
  ss0 = slot 32 align 32
block0(v0: v256, v1: v128, v2: i64):
  v3 = vconcat v1, v1
  v4 = vhalf.lo v0
  v5 = vhalf.hi v0
  v6 = vconcat v4, v5
  v7 = iconst.i8 7
  v8 = splat.i8x32 v7
  v9 = viadd.i8x32 v3, v8
  v10 = vbitmask.i8x32 v9
  v11 = iconst.i16 11
  v12 = splat.i16x16 v11
  v13 = visub.i16x16 v9, v12
  v14 = iconst.i32 3
  v15 = splat.i32x8 v14
  v16 = vimul.i32x8 v13, v15
  v17 = insertlane.i32x8 v16, v10, 7
  v18 = extractlane.i32x8 v17, 7
  v19 = splat.i64x4 v2
  v20 = vicmp.i64x4 eq v17, v19
  v21 = vselect v20, v6, v19
  v22 = fconst.f32 0x3fc00000
  v23 = splat.f32x8 v22
  v24 = vfadd.f32x8 v23, v21
  v25 = vstof.f32x8 v17
  v26 = vftos_sat.i32x8 v25
  v27 = fconst.f64 0x3ff8000000000000
  v28 = splat.f64x4 v27
  v29 = vfmul.f64x4 v28, v28
  v30 = vfcmp.f64x4 lt v28, v29
  v31 = vreduce_iadd.i32x8 v26
  v32 = iadd v18, v31
  v33 = insertlane.i32x8 v30, v32, 0
  v34 = stack_addr ss0
  store v33, v34
  v35 = load.v256 v34
  v36 = vbxor.i64x4 v35, v24
  return v36
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e}"));

    // Text round-trip.
    let printed = crate::print::module_to_string(&m);
    assert!(printed.contains("vconcat"));
    assert!(printed.contains("vhalf.lo"));
    assert!(printed.contains("vhalf.hi"));
    assert!(printed.contains("v256"));
    let reparsed = parse_module(&printed).unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
    verify_module(&reparsed).unwrap_or_else(|e| panic!("reverify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&reparsed), printed);

    // Wire (sidecar) round-trip.
    let wire_bytes = crate::sidecar::encode_wire_module(&m).unwrap();
    let decoded = crate::sidecar::decode_wire_module(&wire_bytes).unwrap_or_else(|e| panic!("wire decode failed: {e}"));
    verify_module(&decoded).unwrap_or_else(|e| panic!("wire verify failed: {e}"));
    assert_eq!(crate::print::module_to_string(&decoded), printed);
}

#[test]
fn v256_verifier_rejects_invalid_ir() {
    let cases = [
        // vconcat needs two v128 operands.
        ("func @f(v256, v128) -> v256 export {\nblock0(v0: v256, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        ("func @f(i64, v128) -> v256 export {\nblock0(v0: i64, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        // vhalf needs a v256 operand.
        ("func @f(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vhalf.lo v0\n  return v1\n}\n", "vhalf"),
        ("func @f(i64) -> v128 export {\nblock0(v0: i64):\n  v1 = vhalf.hi v0\n  return v1\n}\n", "vhalf"),
        // 128-bit shape on v256 operand, and 256-bit shape on v128 operand.
        ("func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = viadd.i32x4 v0, v0\n  return v1\n}\n", "v128"),
        ("func @f(v128) -> v256 export {\nblock0(v0: v128):\n  v1 = viadd.i32x8 v0, v0\n  return v1\n}\n", "v256"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = extractlane.i32x8 v0, 0\n  return v1\n}\n", "extractlane"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = vbitmask.i8x32 v0\n  return v1\n}\n", "vbitmask"),
        ("func @f(v128) -> i32 export {\nblock0(v0: v128):\n  v1 = vreduce_iadd.i32x8 v0\n  return v1\n}\n", "vreduce"),
        // vselect mixing v128 and v256.
        ("func @f(v256, v128) -> v256 export {\nblock0(v0: v256, v1: v128):\n  v2 = vselect v0, v1, v0\n  return v2\n}\n", "vselect"),
        // shuffle rejects v256.
        ("func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = shuffle v0, v0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]\n  return v1\n}\n", "shuffle"),
        // 128-bit-only vector ops rejected on wide shapes.
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vpopcnt.i8x32 v0\n  return v1\n}\n", "invalid"),
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vswizzle.i8x32 v0, v0\n  return v1\n}\n", "invalid"),
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vsqdmulh.i16x16 v0, v0\n  return v1\n}\n", "invalid"),
        // bitcast and scalar select reject v256.
        ("func @f(v256) -> i128 export {\nblock0(v0: v256):\n  v1 = bitcast.i128 v0\n  return v1\n}\n", "bitcast"),
        ("func @f(i8, v256) -> v256 export {\nblock0(v0: i8, v1: v256):\n  v2 = select v0, v1, v1\n  return v2\n}\n", "select"),
        // Atomic ops reject vector types (v256 and v128).
        ("func @f(i64) -> v256 export {\nblock0(v0: i64):\n  v1 = atomic_load.v256 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v256) export {\nblock0(v0: i64, v1: v256):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v256) -> v256 export {\nblock0(v0: i64, v1: v256):\n  v2 = atomic_cas.v256 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
        ("func @f(i64) -> v128 export {\nblock0(v0: i64):\n  v1 = atomic_load.v128 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v128) export {\nblock0(v0: i64, v1: v128):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v128) -> v128 export {\nblock0(v0: i64, v1: v128):\n  v2 = atomic_cas.v128 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
    ];
    for (src, needle) in cases {
        let m = parse_module(src).unwrap_or_else(|e| panic!("unexpected parse failure for {src}: {e}"));
        let err = verify_module(&m).expect_err(&format!("verifier should have rejected:\n{src}"));
        assert!(err.msg.contains(needle), "expected error mentioning {needle:?}, got: {}", err.msg);
    }

    // Out-of-range lane index for wide shapes rejected by parser and verifier.
    assert!(parse_module("func @f(v256) -> i8 export {\nblock0(v0: v256):\n  v1 = extractlane.i8x32 v0, 32\n  return v1\n}\n").is_err());
    assert!(parse_module("func @f(v256, f64) -> v256 export {\nblock0(v0: v256, v1: f64):\n  v2 = insertlane.f64x4 v0, v1, 4\n  return v2\n}\n").is_err());
    // Manually construct an out-of-range lane in IR to check verifier too.
    let mut f = Function::new("bad_lane", Signature::new(&[Type::V256], &[Type::F64]));
    let b = f.append_block();
    let p = f.append_block_param(b, Type::V256);
    let ex = f.make_inst(InstData::ExtractLane { shape: VecShape::F64x4, lane: 4, arg: p }, &[Type::F64]);
    f.append_inst(b, ex);
    let r = f.first_result(ex);
    let args = f.make_list(&[r]);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(b, ret);
    assert!(crate::verify::verify_function(&f, None).is_err());
}

#[test]
fn v256_builder_uninitialized_var_materializes_valid_zero() {
    let mut f = Function::new("v256_zero", Signature::new(&[], &[Type::V256]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    b.seal_block(entry);
    let var = b.declare_var(Type::V256);
    let v = b.use_var(var);
    b.ret(&[v]);
    b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
}
