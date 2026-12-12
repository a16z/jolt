//! Mach-O binary-archive inspection for verifying compiled Metal compute
//! pipelines emit no outlined `(__TEXT, __text)` device helper functions.

const CPU_TYPE_APPLE_GPU_64: u32 = 0x0100_0013;
const MH_MAGIC_64: [u8; 4] = [0xcf, 0xfa, 0xed, 0xfe];
const MH_OBJECT: u32 = 1;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

/// Result of parsing a serialized `MTLBinaryArchive` for one pipeline.
#[derive(Debug, Eq, PartialEq)]
pub struct PipelineArchiveInspection {
    pub gpu_objects: usize,
    pub outlined_text_functions: Vec<String>,
}

struct MachoSection {
    sectname: Vec<u8>,
    segname: Vec<u8>,
    offset: usize,
    size: usize,
    flags: u32,
}

struct MachoSymtab {
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
}

fn add(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("offset overflow ({a}+{b})"))
}

fn mul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("size overflow ({a}*{b})"))
}

fn slice_at(bytes: &[u8], off: usize, len: usize) -> Result<&[u8], String> {
    bytes
        .get(off..add(off, len)?)
        .ok_or_else(|| format!("truncated {len}B at {off}"))
}

fn le32(b: &[u8], off: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        slice_at(b, off, 4)?.try_into().map_err(|_| "le32")?,
    ))
}

fn le64(b: &[u8], off: usize) -> Result<u64, String> {
    Ok(u64::from_le_bytes(
        slice_at(b, off, 8)?.try_into().map_err(|_| "le64")?,
    ))
}

fn be32(b: &[u8], off: usize) -> Result<u32, String> {
    Ok(u32::from_be_bytes(
        slice_at(b, off, 4)?.try_into().map_err(|_| "be32")?,
    ))
}

fn trim_nul(raw: &[u8]) -> Vec<u8> {
    let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    raw.get(..n).unwrap_or(raw).to_vec()
}

fn parse_macho64_commands(
    object: &[u8],
) -> Result<(usize, Vec<MachoSection>, Vec<MachoSymtab>), String> {
    if object.get(0..4) != Some(&MH_MAGIC_64) {
        return Err("expected 64-bit Mach-O header".to_owned());
    }
    let ncmds = le32(object, 16)? as usize;
    let commands_end = add(32, le32(object, 20)? as usize)?;
    if commands_end > object.len() {
        return Err("Mach-O load commands exceed object size".to_owned());
    }
    let (mut sections, mut symtabs, mut off) = (Vec::new(), Vec::new(), 32usize);
    for _ in 0..ncmds {
        let cmd = le32(object, off)?;
        let size = le32(object, add(off, 4)?)? as usize;
        let next = add(off, size)?;
        if size < 8 || next > commands_end {
            return Err(format!("invalid load command size {size} at {off}"));
        }
        if cmd == 0x19 {
            let nsects = le32(object, add(off, 64)?)? as usize;
            if size < 72 || add(72, mul(nsects, 80)?)? > size {
                return Err(format!("truncated LC_SEGMENT_64 at {off}"));
            }
            for i in 0..nsects {
                let s = add(add(off, 72)?, mul(i, 80)?)?;
                sections.push(MachoSection {
                    sectname: trim_nul(slice_at(object, s, 16)?),
                    segname: trim_nul(slice_at(object, add(s, 16)?, 16)?),
                    size: usize::try_from(le64(object, add(s, 40)?)?)
                        .map_err(|_| "section size exceeds usize".to_owned())?,
                    offset: le32(object, add(s, 48)?)? as usize,
                    flags: le32(object, add(s, 64)?)?,
                });
            }
        } else if cmd == 2 {
            if size < 24 {
                return Err(format!("truncated LC_SYMTAB at {off}"));
            }
            symtabs.push(MachoSymtab {
                symoff: le32(object, add(off, 8)?)? as usize,
                nsyms: le32(object, add(off, 12)?)? as usize,
                stroff: le32(object, add(off, 16)?)? as usize,
                strsize: le32(object, add(off, 20)?)? as usize,
            });
        }
        off = next;
    }
    if off != commands_end {
        return Err("Mach-O load commands did not end at sizeofcmds".to_owned());
    }
    Ok((commands_end, sections, symtabs))
}

fn inspect_gpu_object(object: &[u8]) -> Result<Vec<String>, String> {
    if le32(object, 4)? != CPU_TYPE_APPLE_GPU_64 || le32(object, 12)? != MH_OBJECT {
        return Err("embedded Mach-O is not Apple GPU 64-bit MH_OBJECT".to_owned());
    }
    let (commands_end, sections, symtabs) = parse_macho64_commands(object)?;
    let mut is_text = vec![false; sections.len()];
    let mut text_count = 0usize;
    for (idx, s) in sections.iter().enumerate() {
        if s.sectname == b"__text" && s.segname == b"__TEXT" {
            if s.size == 0
                || s.offset < commands_end
                || add(s.offset, s.size)? > object.len()
                || (s.flags & 0xff) != 0
                || (s.flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) == 0
            {
                return Err("invalid GPU (__TEXT, __text) section".to_owned());
            }
            if let Some(slot) = is_text.get_mut(idx) {
                *slot = true;
            }
            text_count = text_count.saturating_add(1);
        }
    }
    if text_count == 0 {
        return Err("GPU Mach-O has no (__TEXT, __text) section".to_owned());
    }
    let [symtab] = symtabs.as_slice() else {
        return Err("GPU Mach-O must have exactly one LC_SYMTAB".to_owned());
    };
    if symtab.nsyms == 0
        || add(symtab.symoff, mul(symtab.nsyms, 16)?)? > object.len()
        || add(symtab.stroff, symtab.strsize)? > object.len()
    {
        return Err("invalid GPU Mach-O LC_SYMTAB".to_owned());
    }
    let strtab = slice_at(object, symtab.stroff, symtab.strsize)?;
    let (mut external, mut outlined) = (0usize, Vec::new());
    for i in 0..symtab.nsyms {
        let e = add(symtab.symoff, mul(i, 16)?)?;
        let strx = le32(object, e)? as usize;
        let n_type = *slice_at(object, add(e, 4)?, 1)?
            .first()
            .ok_or("missing n_type")?;
        let n_sect = *slice_at(object, add(e, 5)?, 1)?
            .first()
            .ok_or("missing n_sect")? as usize;
        if (n_type & 0xe0) != 0 || (n_type & 0x0e) != 0x0e {
            continue;
        }
        let valid_text = n_sect
            .checked_sub(1)
            .and_then(|idx| is_text.get(idx))
            .copied()
            .ok_or_else(|| format!("symbol {i} section {n_sect} out of range"))?;
        if !valid_text {
            continue;
        }
        let tail = strtab
            .get(strx..)
            .ok_or_else(|| format!("symbol {i} strx out of range"))?;
        let nul = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| format!("symbol {i} missing NUL"))?;
        let name = std::str::from_utf8(tail.get(..nul).ok_or("symbol slice")?)
            .map_err(|_| format!("symbol {i} invalid UTF-8"))?;
        if (n_type & 0x01) != 0 {
            external = external.saturating_add(1);
        } else {
            outlined.push(name.to_owned());
        }
    }
    if external == 0 {
        return Err("GPU Mach-O has no external (__TEXT, __text) entry symbol".to_owned());
    }
    Ok(outlined)
}

/// Parses a serialized `MTLBinaryArchive` and returns the count of inspected
/// Apple GPU `(__TEXT, __compute)` objects and any local `(__TEXT, __text)` symbols.
pub fn inspect_pipeline_binary_archive(bytes: &[u8]) -> Result<PipelineArchiveInspection, String> {
    if bytes.len() < 8 {
        return Err("binary archive too short for fat header".to_owned());
    }
    let magic = be32(bytes, 0)?;
    if magic != 0xcafe_babe && magic != 0xcbfe_babe {
        return Err(format!("unrecognized binary archive magic 0x{magic:08x}"));
    }
    let narch = be32(bytes, 4)? as usize;
    if narch == 0 || add(8, mul(narch, 20)?)? > bytes.len() {
        return Err("invalid fat architecture table".to_owned());
    }
    let (mut gpu_objects, mut outlined_text_functions) = (0usize, Vec::new());
    for arch in 0..narch {
        let entry = add(8, mul(arch, 20)?)?;
        if be32(bytes, entry)? != CPU_TYPE_APPLE_GPU_64 {
            continue;
        }
        let outer = slice_at(
            bytes,
            be32(bytes, add(entry, 8)?)? as usize,
            be32(bytes, add(entry, 12)?)? as usize,
        )?;
        if outer.get(0..4) != Some(&MH_MAGIC_64) {
            continue;
        }
        for s in parse_macho64_commands(outer)?.1 {
            if s.sectname != b"__compute" || s.segname != b"__TEXT" {
                continue;
            }
            let payload = slice_at(outer, s.offset, s.size)?;
            let mut cursor = 0usize;
            while add(cursor, 32).is_ok_and(|end| end <= payload.len()) {
                let Some(rel) = payload
                    .get(cursor..)
                    .and_then(|w| w.windows(4).position(|x| x == MH_MAGIC_64))
                else {
                    break;
                };
                let base = add(cursor, rel)?;
                cursor = add(base, 4)?;
                if le32(payload, add(base, 4)?)? != CPU_TYPE_APPLE_GPU_64
                    || le32(payload, add(base, 12)?)? != MH_OBJECT
                {
                    continue;
                }
                let slice = payload.get(base..).ok_or("GPU object out of bounds")?;
                outlined_text_functions.extend(inspect_gpu_object(slice)?);
                gpu_objects = gpu_objects.saturating_add(1);
            }
        }
    }
    if gpu_objects == 0 {
        return Err("binary archive contained no Apple GPU (__TEXT, __compute) object".to_owned());
    }
    Ok(PipelineArchiveInspection {
        gpu_objects,
        outlined_text_functions,
    })
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "synthetic Mach-O fixture construction uses small fixed sizes"
)]
mod tests {
    use super::*;

    const VALID_FLAGS: u32 = S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
    const TEXT: [u8; 16] = [0x38, 0, 0, 0, 0x88, 0, 0, 0, 0, 0, 0, 0, 0x88, 0, 0, 0];

    fn le(buf: &mut Vec<u8>, words: &[u32]) {
        for w in words {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn pad16(buf: &mut Vec<u8>, s: &str) {
        let mut raw = [0u8; 16];
        if let Some(d) = raw.get_mut(..s.len()) {
            d.copy_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(&raw);
    }

    fn synthetic_archive(
        cpu: u32,
        text_size: u64,
        flags: u32,
        include_symtab: bool,
        symbols: &[(&str, u8, u8)],
    ) -> Vec<u8> {
        let inner_seg = 72u32 + 160;
        let sizeofcmds = inner_seg + if include_symtab { 24 } else { 0 };
        let cmd_end = 32 + sizeofcmds;
        let symoff = cmd_end + TEXT.len() as u32;
        let (mut strtab, mut nlist) = (vec![0u8], Vec::new());
        for &(name, ty, sect) in symbols {
            le(&mut nlist, &[strtab.len() as u32]);
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            nlist.extend_from_slice(&[ty, sect, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
        let mut inner = Vec::new();
        le(
            &mut inner,
            &[
                0xfeed_facf,
                cpu,
                0,
                MH_OBJECT,
                1 + u32::from(include_symtab),
                sizeofcmds,
                0,
                0,
                0x19,
                inner_seg,
            ],
        );
        inner.extend_from_slice(&[0u8; 56]);
        le(&mut inner, &[2, 0]);
        pad16(&mut inner, "__text");
        pad16(&mut inner, "__TEXT");
        inner.extend_from_slice(&0u64.to_le_bytes());
        inner.extend_from_slice(&text_size.to_le_bytes());
        le(&mut inner, &[cmd_end, 0, 0, 0, flags]);
        inner.extend_from_slice(&[0u8; 12]);
        pad16(&mut inner, "__const");
        pad16(&mut inner, "__DATA");
        inner.extend_from_slice(&[0u8; 48]);
        if include_symtab {
            le(
                &mut inner,
                &[
                    2,
                    24,
                    symoff,
                    symbols.len() as u32,
                    symoff + nlist.len() as u32,
                    strtab.len() as u32,
                ],
            );
        }
        inner.extend_from_slice(&TEXT);
        if include_symtab {
            inner.extend_from_slice(&nlist);
            inner.extend_from_slice(&strtab);
        }

        let outer_seg = 152u32;
        let mut outer = Vec::new();
        le(
            &mut outer,
            &[0xfeed_facf, cpu, 0, 6, 1, outer_seg, 0, 0, 0x19, outer_seg],
        );
        outer.extend_from_slice(&[0u8; 56]);
        le(&mut outer, &[1, 0]);
        pad16(&mut outer, "__compute");
        pad16(&mut outer, "__TEXT");
        outer.extend_from_slice(&0u64.to_le_bytes());
        outer.extend_from_slice(&(inner.len() as u64).to_le_bytes());
        le(&mut outer, &[32 + outer_seg]);
        outer.extend_from_slice(&[0u8; 28]);
        outer.extend_from_slice(&inner);

        let mut archive = Vec::new();
        for w in [0xcbfe_babe, 1, cpu, 0, 28, outer.len() as u32, 0] {
            archive.extend_from_slice(&w.to_be_bytes());
        }
        archive.extend_from_slice(&outer);
        archive
    }

    #[test]
    fn binary_archive_scanner_validates_and_detects_outlined_helpers() {
        let entry = [("_agc.main", 0x0f, 1)];
        let bad_cases = [
            Vec::new(),
            synthetic_archive(CPU_TYPE_APPLE_GPU_64, 0, VALID_FLAGS, true, &entry),
            synthetic_archive(CPU_TYPE_APPLE_GPU_64, 1024, VALID_FLAGS, true, &entry),
            synthetic_archive(CPU_TYPE_APPLE_GPU_64, 16, 0, true, &entry),
            synthetic_archive(0x0100_000c, 16, VALID_FLAGS, true, &entry),
            synthetic_archive(CPU_TYPE_APPLE_GPU_64, 16, VALID_FLAGS, false, &[]),
            synthetic_archive(
                CPU_TYPE_APPLE_GPU_64,
                16,
                VALID_FLAGS,
                true,
                &[("l_helper", 0x0e, 1)],
            ),
        ];
        for bytes in bad_cases {
            assert!(inspect_pipeline_binary_archive(&bytes).is_err());
        }

        let clean = synthetic_archive(
            CPU_TYPE_APPLE_GPU_64,
            16,
            VALID_FLAGS,
            true,
            &[("_agc.main", 0x0f, 1), ("l_const", 0x0e, 2)],
        );
        assert_eq!(
            inspect_pipeline_binary_archive(&clean),
            Ok(PipelineArchiveInspection {
                gpu_objects: 1,
                outlined_text_functions: Vec::new(),
            })
        );

        let outlined = synthetic_archive(
            CPU_TYPE_APPLE_GPU_64,
            16,
            VALID_FLAGS,
            true,
            &[
                ("_agc.main", 0x0f, 1),
                ("l_const", 0x0e, 2),
                ("l__Z6helperv", 0x0e, 1),
            ],
        );
        assert_eq!(
            inspect_pipeline_binary_archive(&outlined),
            Ok(PipelineArchiveInspection {
                gpu_objects: 1,
                outlined_text_functions: vec!["l__Z6helperv".to_owned()],
            })
        );
    }
}
