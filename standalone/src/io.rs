// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Reading OBJ (tobj), glTF/GLB (gltf) and PLY (own reader, ASCII and binary), and writing OBJ (`export.rs` writes .glb).

use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Polygons as CSR (`indptr`, `flat`), one material index per face into `materials`. UVs are per corner (one per entry
/// of `flat`, OBJ's way up: v grows upwards) so a vertex on a UV seam can have one UV per face; empty when there are none.
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub points: Vec<f64>,
    pub indptr: Vec<i64>,
    pub flat: Vec<i64>,
    pub material: Vec<i64>,
    pub materials: Vec<String>,
    pub uv: Vec<[f64; 2]>,
    pub textures: Vec<Option<Texture>>, // per material, its colour image when the file names one
    pub normals: Vec<[f64; 3]>, // per corner, the file's own shading; empty: none, so smooth ones are worked out
    pub surfaces: Vec<Surface>, // per material, how the file says it looks (empty: not known)
    pub notes: Vec<String>,     // what the reader left out or changed, in plain words
}

/// A material as a glTF file writes it, kept whole so a copy looks the same: each texture's `index` is a place in `images`.
#[derive(Clone, Debug, Default)]
pub struct Surface {
    pub json: Value,
    pub images: Vec<(Texture, Value)>, // with its glTF sampler
}

impl Surface {
    /// The image a texture of this material shows, by its place in the JSON.
    pub fn image(&self, at: &str) -> Option<Texture> {
        Some(self.images.get(self.json.pointer(at)?["index"].as_u64()? as usize)?.0.clone())
    }

    /// The material without its images, for a result whose UVs they don't fit.
    pub fn plain(&self) -> Surface {
        let mut json = self.json.clone();
        fn strip(v: &mut Value) {
            if let Value::Object(map) = v {
                map.retain(|_, v| v.get("index").is_none());
                map.values_mut().for_each(strip);
            }
        }
        let had = |path: &str| self.json.pointer(path).is_some();
        strip(&mut json);
        if had("/pbrMetallicRoughness/metallicRoughnessTexture") {
            json["pbrMetallicRoughness"]["metallicFactor"] = json!(0.0); // the factors only make sense with their image
            json["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.8);
        }
        if let Value::Object(map) = &mut json {
            if had("/emissiveTexture") {
                map.remove("emissiveFactor");
            }
            if had("/pbrMetallicRoughness/baseColorTexture") {
                map.remove("alphaMode");
                map.remove("alphaCutoff");
            }
        }
        Surface { json, images: vec![] }
    }
}

impl Mesh {
    /// Leaves out the images whose files aren't there, so a file can still be written. Returns their names.
    pub fn drop_missing_images(&mut self) -> Vec<String> {
        let gone = |t: &Texture| match t {
            Texture::File(p) if !p.is_file() => Some(p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())),
            _ => None,
        };
        let mut names = Vec::new();
        for s in &mut self.surfaces {
            let lost: Vec<Option<String>> = s.images.iter().map(|i| gone(&i.0)).collect();
            fn strip(v: &mut Value, lost: &[Option<String>]) {
                if let Value::Object(map) = v {
                    map.retain(|_, v| v.get("index").and_then(Value::as_u64).is_none_or(|i| lost[i as usize].is_none()));
                    map.values_mut().for_each(|v| strip(v, lost));
                }
            }
            let shiny = s.json.pointer("/pbrMetallicRoughness/metallicRoughnessTexture").is_some();
            strip(&mut s.json, &lost);
            if shiny && s.json.pointer("/pbrMetallicRoughness/metallicRoughnessTexture").is_none() {
                s.json["pbrMetallicRoughness"]["metallicFactor"] = json!(0.0); // without its image it would be all metal
            }
            names.extend(lost.into_iter().flatten());
        }
        for t in &mut self.textures {
            if let Some(name) = t.as_ref().and_then(gone) {
                names.push(name);
                *t = None;
            }
        }
        names.sort();
        names.dedup();
        names
    }
}

/// Where a material's colour image is: a file, or bytes inside a .glb.
#[derive(Clone)]
pub enum Texture {
    File(std::path::PathBuf),
    Bytes(std::sync::Arc<Vec<u8>>),
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Texture::File(p) => write!(f, "File({})", p.display()),
            Texture::Bytes(b) => write!(f, "Bytes({} bytes)", b.len()),
        }
    }
}

impl Texture {
    pub fn load(&self) -> Result<image::RgbaImage, String> {
        match self {
            Texture::File(p) => image::open(p).map(|i| i.to_rgba8()).map_err(|e| format!("{}: {e}", p.display())),
            Texture::Bytes(b) => image::load_from_memory(b).map(|i| i.to_rgba8()).map_err(|e| format!("texture in the model: {e}")),
        }
    }
}

impl Mesh {
    pub fn faces(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }
    pub fn face(&self, f: usize) -> &[i64] {
        &self.flat[self.indptr[f] as usize..self.indptr[f + 1] as usize]
    }
    fn push_face(&mut self, face: impl IntoIterator<Item = i64>, material: i64) {
        self.flat.extend(face);
        self.indptr.push(self.flat.len() as i64);
        self.material.push(material);
    }
    fn new() -> Mesh {
        Mesh { indptr: vec![0], ..Default::default() }
    }
}

pub fn read(path: &Path) -> Result<Mesh, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let mesh = match ext.as_str() {
        "obj" => read_obj(path)?,
        "gltf" | "glb" => read_gltf(path)?,
        "ply" => read_ply(path)?,
        "stl" => read_stl(path)?,
        _ => return Err(format!("{}: only .obj, .gltf, .glb, .ply and .stl can be read", path.display())),
    };
    let nv = (mesh.points.len() / 3) as i64;
    if mesh.flat.iter().any(|&v| v < 0 || v >= nv) {
        return Err(format!("{}: a face uses a vertex that isn't there", path.display()));
    }
    if mesh.faces() == 0 {
        return Err(format!("{}: no faces", path.display()));
    }
    if !mesh.uv.is_empty() && mesh.uv.len() != mesh.flat.len() {
        return Err(format!("{}: UVs don't match the faces", path.display()));
    }
    let mesh = usable(mesh);
    if mesh.faces() == 0 {
        return Err(format!("{}: none of its faces can be used. {}", path.display(), mesh.notes.join(" ")));
    }
    Ok(mesh)
}

/// The mesh without the faces nothing can be done with: on a corner whose place isn't a number, or with fewer than
/// three different corners. A corner a face names twice in a row is there once. What was left out goes in the notes.
fn usable(mesh: Mesh) -> Mesh {
    let real: Vec<bool> = mesh.points.chunks_exact(3).map(|p| p.iter().all(|x| x.is_finite())).collect();
    let place = |c: usize| { // corners at one place are one, also when the file repeats the point (glTF)
        let v = mesh.flat[c] as usize;
        [0, 1, 2].map(|k| mesh.points[3 * v + k])
    };
    let mut out = Mesh { indptr: vec![0], points: vec![], flat: vec![], material: vec![], uv: vec![], normals: vec![], ..mesh.clone() };
    let (mut nowhere, mut thin, mut changed) = (0usize, 0usize, false);
    for f in 0..mesh.faces() {
        let corners = mesh.indptr[f] as usize..mesh.indptr[f + 1] as usize;
        if corners.clone().any(|c| !real[mesh.flat[c] as usize]) {
            nowhere += 1;
            continue;
        }
        let mut kept: Vec<usize> = corners.clone().collect();
        kept.dedup_by(|a, b| place(*a) == place(*b));
        while kept.len() > 1 && place(kept[0]) == place(kept[kept.len() - 1]) {
            kept.pop();
        }
        let twice = (0..kept.len()).any(|i| kept[..i].iter().any(|&c| place(c) == place(kept[i])));
        if kept.len() < 3 || twice {
            thin += 1;
            continue;
        }
        changed |= kept.len() < corners.len();
        for &c in &kept {
            out.flat.push(mesh.flat[c]);
            out.uv.extend(mesh.uv.get(c));
            out.normals.extend(mesh.normals.get(c));
        }
        out.indptr.push(out.flat.len() as i64);
        out.material.push(mesh.material[f]);
    }
    let faces = |n: usize| if n == 1 { "1 face".to_string() } else { format!("{n} faces") };
    if nowhere > 0 {
        out.notes.push(format!("{} left out: a corner's position isn't a number.", faces(nowhere)));
    }
    if thin > 0 {
        out.notes.push(format!("{} left out: fewer than three different corners, or a corner used twice.", faces(thin)));
    }
    if nowhere + thin == 0 && !changed && real.iter().all(|&r| r) {
        return mesh;
    }
    out.points = mesh.points.clone();
    compact(&out)
}

/// STL, binary or text: loose triangles without materials or UVs (`weld` joins them).
fn read_stl(path: &Path) -> Result<Mesh, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let bytes = fs::read(path).map_err(|e| bad(&e.to_string()))?;
    let mut mesh = Mesh::new();
    let count = bytes.get(80..84).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let whole = count.is_some_and(|n| (bytes.len() as u64 - 84) >= 50 * n as u64);
    // Many binary files start with "solid" too, so the length decides first.
    let text = bytes.trim_ascii_start().starts_with(b"solid").then(|| String::from_utf8_lossy(&bytes)).filter(|t| t.contains("facet") || t.contains("endsolid"));
    match (count, text) {
        (Some(n), None) if whole => {
            for t in bytes[84..84 + 50 * n].chunks_exact(50) {
                mesh.points.extend(t[12..48].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64));
            }
        }
        (_, Some(text)) => {
            let mut words = text.split_ascii_whitespace();
            while let Some(word) = words.next() {
                if word == "vertex" {
                    for _ in 0..3 {
                        mesh.points.push(words.next().and_then(|w| w.parse().ok()).ok_or_else(|| bad("a vertex isn't three numbers"))?);
                    }
                }
            }
            if mesh.points.len() % 9 != 0 {
                return Err(bad("a facet doesn't have three corners"));
            }
        }
        _ => return Err(bad("not an STL file, or it ends early")),
    }
    for f in 0..mesh.points.len() as i64 / 9 {
        mesh.push_face(vec![3 * f, 3 * f + 1, 3 * f + 2], -1);
    }
    Ok(mesh)
}

fn read_obj(path: &Path) -> Result<Mesh, String> {
    let options = tobj::LoadOptions { single_index: false, triangulate: false, ignore_points: true, ignore_lines: true };
    let (models, materials) = tobj::load_obj(path, &options).map_err(|e| format!("{}: not an OBJ file, or it is damaged ({e})", path.display()))?;
    let mut mesh = Mesh::new();
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut notes = Vec::new();
    let materials = materials.unwrap_or_else(|_| {
        notes.push("The .mtl file with its materials is missing or can't be read, so its colours and textures are left out.".into());
        vec![]
    });
    mesh.notes = notes;
    for m in materials {
        mesh.surfaces.push(obj_surface(&m, folder));
        mesh.textures.push(m.diffuse_texture.filter(|t| !t.trim().is_empty()).map(|t| Texture::File(folder.join(t.trim()))));
        mesh.materials.push(m.name);
    }
    let (mut every_uv, mut every_normal) = (true, true);
    for model in models {
        let m = &model.mesh;
        let offset = (mesh.points.len() / 3) as i64;
        mesh.points.extend(m.positions.iter().map(|&x| x as f64));
        let material = m.material_id.map_or(-1, |k| k as i64);
        let mut at = 0usize;
        let count = if m.face_arities.is_empty() { m.indices.len() / 3 } else { m.face_arities.len() };
        let has_uv = m.texcoord_indices.len() == m.indices.len() && !m.texcoords.is_empty();
        every_uv &= has_uv;
        if has_uv {
            mesh.uv.extend(m.texcoord_indices.iter().map(|&t| [m.texcoords[2 * t as usize] as f64, m.texcoords[2 * t as usize + 1] as f64]));
        }
        let has_normal = m.normal_indices.len() == m.indices.len() && !m.normals.is_empty();
        every_normal &= has_normal;
        if has_normal {
            mesh.normals.extend(m.normal_indices.iter().map(|&t| [0, 1, 2].map(|k| m.normals[3 * t as usize + k] as f64)));
        }
        for f in 0..count {
            let n = if m.face_arities.is_empty() { 3 } else { m.face_arities[f] as usize };
            mesh.push_face(m.indices[at..at + n].iter().map(|&v| v as i64 + offset), material);
            at += n;
        }
    }
    if !every_uv {
        mesh.uv.clear(); // UVs on some parts only: treated as none
    }
    if !every_normal {
        mesh.normals.clear();
    }
    Ok(mesh)
}

/// An OBJ material in glTF's words: its colour, see-through share, colour image and normal map.
fn obj_surface(m: &tobj::Material, folder: &Path) -> Surface {
    let mut out = Surface { json: json!({"name": m.name}), images: vec![] };
    let mut put = |file: &Option<String>| {
        let file = file.as_ref().map(|f| f.trim()).filter(|f| !f.is_empty() && !f.starts_with('-'))?;
        out.images.push((Texture::File(folder.join(file)), Value::Null));
        Some(json!({"index": out.images.len() - 1}))
    };
    let (color, normal) = (put(&m.diffuse_texture), put(&m.normal_texture.clone().or_else(|| m.unknown_param.get("norm").cloned())));
    let kd = if color.is_some() { [1.0; 3] } else { m.diffuse.unwrap_or([1.0; 3]) };
    let alpha = m.dissolve.unwrap_or(1.0).clamp(0.0, 1.0);
    out.json["pbrMetallicRoughness"] = json!({"baseColorFactor": [kd[0].clamp(0.0, 1.0), kd[1].clamp(0.0, 1.0), kd[2].clamp(0.0, 1.0), alpha], "metallicFactor": 0.0, "roughnessFactor": 0.8});
    if alpha < 1.0 {
        out.json["alphaMode"] = json!("BLEND");
    }
    if let Some(c) = color {
        out.json["pbrMetallicRoughness"]["baseColorTexture"] = c;
    }
    if let Some(n) = normal {
        out.json["normalTexture"] = n;
    }
    out
}

/// `%20` and the like in a glTF file name, back to the characters they stand for.
fn unescape(uri: &str) -> String {
    let (raw, mut out, mut i) = (uri.as_bytes(), Vec::new(), 0);
    while i < raw.len() {
        let code = (raw[i] == b'%').then(|| raw.get(i + 1..i + 3)).flatten().and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(code.unwrap_or(raw[i]));
        i += if code.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The bytes a base64 text stands for (an image written inside a .gltf).
fn base64(text: &str) -> Vec<u8> {
    let (mut out, mut bits, mut held) = (Vec::with_capacity(text.len() * 3 / 4), 0u32, 0);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => continue,
        };
        bits = bits << 6 | v as u32;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    out
}

/// The materials of a glTF file as they are written, and their images. `raw` is the file's JSON.
fn gltf_surfaces(raw: &Value, buffers: &[gltf::buffer::Data], folder: &Path) -> (Vec<Surface>, bool) {
    let image = |t: usize| -> Option<(Texture, Value)> {
        let texture = &raw["textures"][t];
        // webp or ktx2 images sit behind an extension: only the plain one can be passed on
        let image = &raw["images"][texture["source"].as_u64()? as usize];
        let sampler = texture["sampler"].as_u64().map_or(Value::Null, |s| raw["samplers"][s as usize].clone());
        let texture = match image["uri"].as_str() {
            Some(uri) if uri.starts_with("data:") => Texture::Bytes(std::sync::Arc::new(base64(uri.split_once(',')?.1))),
            Some(uri) => Texture::File(folder.join(unescape(uri))),
            None => {
                let view = &raw["bufferViews"][image["bufferView"].as_u64()? as usize];
                let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
                let bytes = buffers.get(view["buffer"].as_u64()? as usize)?.get(start..start.checked_add(view["byteLength"].as_u64()? as usize)?)?;
                Texture::Bytes(std::sync::Arc::new(bytes.to_vec()))
            }
        };
        Some((texture, sampler))
    };
    let mut dropped = false;
    fn walk(v: &mut Value, images: &mut Vec<(Texture, Value)>, dropped: &mut bool, image: &dyn Fn(usize) -> Option<(Texture, Value)>) {
        let Value::Object(map) = v else { return };
        map.retain(|_, v| {
            let Some(t) = v.get("index").and_then(Value::as_u64) else { return true };
            // a second UV set isn't read, so a texture on it has nothing to sit on
            let found = if v["texCoord"].as_u64().unwrap_or(0) == 0 { image(t as usize) } else { None };
            *dropped |= found.is_none();
            found.map(|f| {
                images.push(f);
                v["index"] = json!(images.len() - 1);
            }).is_some()
        });
        map.values_mut().for_each(|v| walk(v, images, dropped, image));
    }
    let surfaces = raw["materials"].as_array().into_iter().flatten().map(|m| {
        let mut out = Surface { json: m.clone(), images: vec![] };
        walk(&mut out.json, &mut out.images, &mut dropped, &image);
        out
    }).collect();
    (surfaces, dropped)
}

fn read_gltf(path: &Path) -> Result<Mesh, String> {
    let err = |e: gltf::Error| format!("{}: {e}", path.display());
    // Textures are only located here (a bake loads them), so a model whose texture files are missing still opens.
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = if bytes.starts_with(b"glTF") { gltf::Glb::from_slice(&bytes).map_err(err)?.json.into_owned() } else { bytes.clone() };
    let raw: Value = serde_json::from_slice(&text).map_err(|e| format!("{}: not a glTF file, or it is damaged ({e})", path.display()))?;
    let squeezed = raw["extensionsRequired"].as_array().into_iter().flatten().filter_map(Value::as_str).find_map(|e| match e {
        "KHR_draco_mesh_compression" => Some("Draco"),
        "EXT_meshopt_compression" | "KHR_meshopt_compression" => Some("Meshopt"),
        _ => None,
    });
    if let Some(name) = squeezed {
        return Err(format!("{}: the mesh in it is compressed with {name}, which isn't read here. Save it again without compression (Blender can: import it, then export glTF with Compression off)", path.display()));
    }
    let gltf::Gltf { document: doc, blob } = gltf::Gltf::from_slice(&bytes).map_err(err)?;
    drop(bytes);
    let folder = path.parent().unwrap_or(Path::new("."));
    let buffers = gltf::import_buffers(&doc, Some(folder), blob).map_err(err)?;
    let mut mesh = Mesh::new();
    mesh.materials = doc.materials().map(|m| m.name().map_or_else(|| format!("material{}", m.index().unwrap_or(0)), str::to_string)).collect();
    let (surfaces, dropped) = gltf_surfaces(&raw, &buffers, folder);
    if dropped {
        mesh.notes.push("Some textures are left out: they use a second UV set or an image type that isn't read here.".into());
    }
    mesh.textures = surfaces.iter().map(|s| s.image("/pbrMetallicRoughness/baseColorTexture")).collect();
    mesh.surfaces = surfaces;
    let mut left_out: Vec<&str> = Vec::new();
    let mut every_normal = true;
    let mut every_uv = true;
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).ok_or_else(|| format!("{}: no scene", path.display()))?;
    let mut stack: Vec<(gltf::Node, [[f32; 4]; 4])> = scene.nodes().map(|n| (n, IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = mul(parent, node.transform().matrix());
        for child in node.children() {
            stack.push((child, world));
        }
        let Some(m) = node.mesh() else { continue };
        for prim in m.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                left_out.push("lines, points or triangle strips");
                continue;
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else { continue };
            let offset = (mesh.points.len() / 3) as i64;
            let mut count = 0i64;
            for p in positions {
                let w = |r: usize| world[0][r] * p[0] + world[1][r] * p[1] + world[2][r] * p[2] + world[3][r];
                mesh.points.extend([w(0) as f64, w(1) as f64, w(2) as f64]);
                count += 1;
            }
            let indices: Vec<i64> = match reader.read_indices() {
                Some(i) => i.into_u32().map(|v| v as i64).collect(),
                None => (0..count).collect(),
            };
            let material = prim.material().index().map_or(-1, |k| k as i64);
            // glTF's v grows downwards; here it grows upwards, as in OBJ.
            let uvs: Option<Vec<[f64; 2]>> = reader.read_tex_coords(0).map(|t| t.into_f32().map(|[u, v]| [u as f64, 1.0 - v as f64]).collect());
            let uvs = uvs.filter(|t| t.len() == count as usize);
            every_uv &= uvs.is_some();
            // Normals turn with the inverse transpose of the node, whose columns are these cross products.
            let axis = |k: usize| [0, 1, 2].map(|r| world[k][r] as f64);
            let turn = [cross(axis(1), axis(2)), cross(axis(2), axis(0)), cross(axis(0), axis(1))];
            let sign = if dot(axis(0), turn[0]) < 0.0 { -1.0 } else { 1.0 };
            let normals: Option<Vec<[f64; 3]>> = reader.read_normals().map(|n| n.map(|n| {
                let n = [0, 1, 2].map(|r| sign * (0..3).map(|k| turn[k][r] * n[k] as f64).sum::<f64>());
                let l = dot(n, n).sqrt();
                if l > 0.0 { n.map(|x| x / l) } else { [0.0, 0.0, 1.0] }
            }).collect());
            let normals = normals.filter(|t| t.len() == count as usize);
            every_normal &= normals.is_some();
            if prim.get(&gltf::Semantic::Colors(0)).is_some() {
                left_out.push("vertex colours");
            }
            if prim.get(&gltf::Semantic::TexCoords(1)).is_some() {
                left_out.push("a second UV set");
            }
            if prim.get(&gltf::Semantic::Joints(0)).is_some() || prim.morph_targets().len() > 0 {
                left_out.push("the rig and shape keys");
            }
            if indices.iter().any(|&v| v >= count) {
                return Err(format!("{}: a face uses a vertex that isn't there", path.display()));
            }
            for tri in indices.chunks_exact(3) {
                let tri = if sign < 0.0 { [tri[0], tri[2], tri[1]] } else { [tri[0], tri[1], tri[2]] }; // a mirrored node turns its faces over
                if let Some(t) = &normals {
                    mesh.normals.extend(tri.iter().map(|&v| t[v as usize]));
                }
                mesh.push_face(tri.iter().map(|&v| v + offset), material);
                if let Some(t) = &uvs {
                    mesh.uv.extend(tri.iter().map(|&v| t[v as usize]));
                }
            }
        }
    }
    if !every_uv {
        mesh.uv.clear();
    }
    if !every_normal {
        mesh.normals.clear();
    }
    left_out.sort_unstable();
    left_out.dedup();
    if !left_out.is_empty() {
        mesh.notes.push(format!("Not read from this file: {}.", left_out.join(", ")));
    }
    Ok(mesh)
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// Column-major 4x4 product a * b, as glTF stores matrices.
fn mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for (c, col) in out.iter_mut().enumerate() {
        for (r, cell) in col.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------------------ PLY

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Ascii,
    Little,
    Big,
}

struct Property {
    name: String,
    kind: String,
    list: Option<String>, // the count's type, for a list property
}

struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

fn size_of(kind: &str) -> Result<usize, String> {
    Ok(match kind {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "int32" | "uint32" | "float" | "float32" => 4,
        "double" | "float64" => 8,
        _ => return Err(format!("PLY: unknown type {kind}")),
    })
}

fn binary_value(bytes: &[u8], kind: &str, big: bool) -> f64 {
    macro_rules! num {
        ($t:ty) => {{
            let mut raw = [0u8; std::mem::size_of::<$t>()];
            raw.copy_from_slice(&bytes[..std::mem::size_of::<$t>()]);
            (if big { <$t>::from_be_bytes(raw) } else { <$t>::from_le_bytes(raw) }) as f64
        }};
    }
    match kind {
        "char" | "int8" => num!(i8),
        "uchar" | "uint8" => num!(u8),
        "short" | "int16" => num!(i16),
        "ushort" | "uint16" => num!(u16),
        "int" | "int32" => num!(i32),
        "uint" | "uint32" => num!(u32),
        "float" | "float32" => num!(f32),
        _ => num!(f64),
    }
}

fn read_ply(path: &Path) -> Result<Mesh, String> {
    let bad = |what: &str| format!("{}: {what}", path.display());
    let mut input = BufReader::new(fs::File::open(path).map_err(|e| bad(&e.to_string()))?);
    let mut line = String::new();
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    loop {
        line.clear();
        if input.read_line(&mut line).map_err(|e| bad(&e.to_string()))? == 0 {
            return Err(bad("PLY header has no end_header"));
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["format", f, ..] => {
                format = Some(match *f {
                    "ascii" => Format::Ascii,
                    "binary_little_endian" => Format::Little,
                    "binary_big_endian" => Format::Big,
                    _ => return Err(bad("unknown PLY format")),
                })
            }
            ["element", name, count] => elements.push(Element { name: name.to_string(), count: count.parse().map_err(|_| bad("bad element count"))?, props: vec![] }),
            ["property", "list", count, item, name] => {
                let e = elements.last_mut().ok_or_else(|| bad("property before element"))?;
                e.props.push(Property { name: name.to_string(), kind: item.to_string(), list: Some(count.to_string()) });
            }
            ["property", kind, name] => {
                let e = elements.last_mut().ok_or_else(|| bad("property before element"))?;
                e.props.push(Property { name: name.to_string(), kind: kind.to_string(), list: None });
            }
            ["end_header"] => break,
            _ => {}
        }
    }
    let format = format.ok_or_else(|| bad("PLY has no format line"))?;
    let mut rest = Vec::new();
    input.read_to_end(&mut rest).map_err(|e| bad(&e.to_string()))?;
    let mut words = std::str::from_utf8(if format == Format::Ascii { &rest } else { &[] }).map_err(|_| bad("PLY text isn't UTF-8"))?.split_ascii_whitespace();
    let mut at = 0usize;
    let mut next = |kind: &str| -> Result<f64, String> {
        if format == Format::Ascii {
            return words.next().and_then(|w| w.parse().ok()).ok_or_else(|| bad("PLY data ends early or isn't a number"));
        }
        let n = size_of(kind)?;
        let bytes = rest.get(at..at + n).ok_or_else(|| bad("PLY data ends early"))?;
        at += n;
        Ok(binary_value(bytes, kind, format == Format::Big))
    };
    let mut mesh = Mesh::new();
    let mut vertex_uv: Vec<[f64; 2]> = Vec::new();
    for e in &elements {
        // x, y, z, then u, v when the vertices have them (as u v, s t or texture_u texture_v).
        let mut xyz: Vec<Option<usize>> = ["x", "y", "z"].iter().map(|c| e.props.iter().position(|p| p.name == *c)).collect();
        let named = |a: &str, b: &str| e.props.iter().position(|p| p.name == a).zip(e.props.iter().position(|p| p.name == b));
        if let (true, Some((u, v))) = (e.name == "vertex", named("u", "v").or_else(|| named("s", "t")).or_else(|| named("texture_u", "texture_v"))) {
            xyz.extend([Some(u), Some(v)]);
        }
        for _ in 0..if e.props.is_empty() { 0 } else { e.count } {
            let mut point = [0.0; 5];
            for (k, p) in e.props.iter().enumerate() {
                match &p.list {
                    Some(count_kind) => {
                        let n = next(count_kind)? as usize;
                        let mut items = Vec::new(); // `n` is only what the file says: it ends when the data does
                        for _ in 0..n {
                            items.push(next(&p.kind)? as i64);
                        }
                        if e.name == "face" && (p.name == "vertex_indices" || p.name == "vertex_index") && n >= 3 {
                            mesh.push_face(items, -1);
                        }
                    }
                    None => {
                        let value = next(&p.kind)?;
                        if e.name == "vertex" {
                            if let Some(c) = xyz.iter().position(|&i| i == Some(k)) {
                                point[c] = value;
                            }
                        }
                    }
                }
            }
            if e.name == "vertex" {
                mesh.points.extend(&point[..3]);
                if xyz.len() == 5 {
                    vertex_uv.push([point[3], point[4]]);
                }
            }
        }
    }
    if !vertex_uv.is_empty() && vertex_uv.len() == mesh.points.len() / 3 {
        mesh.uv = mesh.flat.iter().map(|&v| vertex_uv.get(v as usize).copied().unwrap_or_default()).collect();
    }
    Ok(mesh)
}

// ------------------------------------------------------------------------------------------------------------ OBJ out

pub fn write_obj(mesh: &Mesh, path: &Path) -> Result<(), String> {
    write_obj_pieces(mesh, &[], path, &[])
}

/// OBJ with each face in the object `piece[face]` (`o name_01`, ...). An empty or all-zero `piece` writes one object.
/// With UVs it also writes `vt` and smooth `vn` (`f v/vt/vn`), and with `maps` a .mtl next to it that names each
/// material's colour (`map_Kd`) and normal map (`norm` and `map_Bump`).
/// A name from a model on one line: a line break in it would start a new statement in the file.
fn one_line(name: &str) -> String {
    name.replace(char::is_control, " ")
}

pub fn write_obj_pieces(mesh: &Mesh, piece: &[usize], path: &Path, maps: &[crate::export::Maps]) -> Result<(), String> {
    let pieces = piece.iter().max().map_or(1, |m| m + 1);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh");
    let w = |e: std::io::Error| e.to_string();
    let has_uv = !mesh.uv.is_empty();
    let own_normals = !mesh.normals.is_empty(); // the mesh's own shading, per corner
    let maps_used = has_uv && maps.iter().any(|m| m.color.is_some() || m.normal.is_some());
    let tint = |m: usize| mesh.surfaces.get(m).and_then(|s| s.json.pointer("/pbrMetallicRoughness/baseColorFactor")).and_then(|c| Some([0, 1, 2, 3].map(|k| c.get(k).and_then(Value::as_f64).unwrap_or(1.0))));
    let maps_used = maps_used || (0..mesh.materials.len()).any(|m| tint(m).is_some());
    if maps_used {
        let folder = path.parent().unwrap_or(Path::new(""));
        // A file next to the OBJ by its name, anything else by its full path; images inside a .glb can't be named.
        let name = |t: &Option<Texture>| match t {
            Some(Texture::File(p)) if p.parent() == Some(folder) => p.file_name().map(|n| n.to_string_lossy().to_string()),
            Some(Texture::File(p)) => Some(std::path::absolute(p).unwrap_or(p.clone()).display().to_string()),
            _ => None,
        };
        let mut text = String::from("# CurioMesh standalone\n");
        for (m, material) in mesh.materials.iter().enumerate() {
            let [r, g, b, alpha] = tint(m).unwrap_or([1.0; 4]);
            text += &format!("\nnewmtl {}\nKd {r} {g} {b}\n", one_line(material));
            if alpha < 1.0 {
                text += &format!("d {alpha}\n");
            }
            let found = if has_uv { maps.get(m).cloned().unwrap_or_default() } else { Default::default() };
            if let Some(file) = name(&found.color) {
                text += &format!("map_Kd {file}\n");
            }
            if let Some(file) = name(&found.normal) {
                text += &format!("norm {file}\nmap_Bump {file}\n");
            }
        }
        let mtl = path.with_extension("mtl");
        fs::write(&mtl, text).map_err(|e| format!("{}: {e}", mtl.display()))?;
    }
    let file = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    writeln!(out, "# CurioMesh standalone").map_err(w)?;
    if maps_used {
        writeln!(out, "mtllib {stem}.mtl").map_err(w)?;
    }
    for p in mesh.points.chunks_exact(3) {
        writeln!(out, "v {} {} {}", p[0], p[1], p[2]).map_err(w)?;
    }
    // One vt per different UV, numbered per corner.
    let mut uv_number: Vec<usize> = Vec::with_capacity(mesh.uv.len());
    if has_uv {
        let mut seen: HashMap<[u64; 2], usize> = HashMap::new();
        for uv in &mesh.uv {
            let next = seen.len() + 1;
            let n = *seen.entry(uv.map(f64::to_bits)).or_insert_with(|| {
                let _ = writeln!(out, "vt {} {}", uv[0], uv[1]);
                next
            });
            uv_number.push(n);
        }
    }
    let mut normal_number: Vec<usize> = Vec::with_capacity(mesh.normals.len());
    if own_normals {
        let mut seen: HashMap<String, usize> = HashMap::new();
        for n in &mesh.normals {
            let next = seen.len() + 1;
            normal_number.push(*seen.entry(format!("{:.6} {:.6} {:.6}", n[0], n[1], n[2])).or_insert_with_key(|line| {
                let _ = writeln!(out, "vn {line}");
                next
            }));
        }
    } else if has_uv {
        for n in crate::export::vertex_normals(mesh) {
            writeln!(out, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2]).map_err(w)?;
        }
    }
    for k in 0..pieces {
        if pieces > 1 {
            writeln!(out, "o {stem}_{:02}", k + 1).map_err(w)?;
        }
        let mut last = i64::MIN;
        for f in (0..mesh.faces()).filter(|&f| piece.get(f).copied().unwrap_or(0) == k) {
            let m = mesh.material[f];
            if m != last && m >= 0 {
                let name = mesh.materials.get(m as usize).cloned().unwrap_or_else(|| format!("material{m}"));
                writeln!(out, "usemtl {}", one_line(&name)).map_err(w)?;
            }
            last = m;
            write!(out, "f").map_err(w)?;
            for c in mesh.indptr[f] as usize..mesh.indptr[f + 1] as usize {
                let v = mesh.flat[c] + 1;
                match (has_uv, own_normals) {
                    (true, true) => write!(out, " {v}/{}/{}", uv_number[c], normal_number[c]),
                    (true, false) => write!(out, " {v}/{}/{v}", uv_number[c]),
                    (false, true) => write!(out, " {v}//{}", normal_number[c]),
                    _ => write!(out, " {v}"),
                }.map_err(w)?;
            }
            writeln!(out).map_err(w)?;
        }
    }
    out.flush().map_err(w)
}

/// Vertices at exactly the same place become one (glTF and some OBJ exports split them at UV seams and hard edges,
/// which would cut the surface into loose pieces). Unused vertices are dropped.
pub fn weld(mesh: &Mesh) -> Mesh {
    let mut index: HashMap<[u64; 3], i64> = HashMap::with_capacity(mesh.points.len() / 3);
    let mut points = Vec::with_capacity(mesh.points.len());
    let mut remap = vec![-1i64; mesh.points.len() / 3];
    let mut used = vec![false; remap.len()];
    for &v in &mesh.flat {
        used[v as usize] = true;
    }
    for (v, p) in mesh.points.chunks_exact(3).enumerate() {
        if !used[v] {
            continue;
        }
        let key = [p[0] + 0.0, p[1] + 0.0, p[2] + 0.0].map(f64::to_bits); // + 0.0 makes -0.0 equal 0.0
        remap[v] = *index.entry(key).or_insert_with(|| {
            points.extend_from_slice(p);
            (points.len() / 3 - 1) as i64
        });
    }
    Mesh { points, flat: mesh.flat.iter().map(|&v| remap[v as usize]).collect(), ..mesh.clone() }
}

/// The same mesh without unused vertices.
pub fn compact(mesh: &Mesh) -> Mesh {
    let mut number = vec![-1i64; mesh.points.len() / 3];
    let mut points = Vec::new();
    let flat = mesh.flat.iter().map(|&v| {
        if number[v as usize] < 0 {
            number[v as usize] = (points.len() / 3) as i64;
            points.extend_from_slice(&mesh.points[v as usize * 3..v as usize * 3 + 3]);
        }
        number[v as usize]
    }).collect();
    Mesh { points, flat, ..mesh.clone() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stl_text_and_binary_read_the_same_corner() {
        let dir = std::env::temp_dir();
        let tris: [[f32; 9]; 2] = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.5, 0.0], [0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 2.0]];
        let (mut text, mut bin) = ("solid a part\n".to_string(), b"solid but binary".to_vec());
        bin.resize(80, b' ');
        bin.extend(2u32.to_le_bytes());
        for t in tris {
            text += "facet normal 0 0 1\nouter loop\n";
            t.chunks_exact(3).for_each(|p| text += &format!("vertex {} {} {:e}\n", p[0], p[1], p[2]));
            text += "endloop\nendfacet\n";
            bin.extend([0u8; 12]);
            t.iter().for_each(|x| bin.extend(x.to_le_bytes()));
            bin.extend([0u8; 2]);
        }
        let (a, b, c) = (dir.join("curiomesh_test_a.stl"), dir.join("curiomesh_test_b.STL"), dir.join("curiomesh_test_c.stl"));
        fs::write(&a, text + "endsolid a part\n").unwrap();
        fs::write(&b, &bin).unwrap();
        fs::write(&c, &bin[..bin.len() - 9]).unwrap();
        let (a, b) = (weld(&read(&a).unwrap()), weld(&read(&b).unwrap()));
        assert_eq!((a.points.len(), a.flat.clone()), (12, vec![0, 1, 2, 0, 2, 3]));
        assert_eq!((a.points, a.flat), (b.points, b.flat));
        assert!(read(&c).unwrap_err().contains("ends early"));
    }

    #[test]
    fn ply_ascii_and_binary_read_the_same_quad() {
        let dir = std::env::temp_dir();
        let ascii = dir.join("curiomesh_test_ascii.ply");
        fs::write(&ascii, "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n").unwrap();
        let mut bin = b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]] {
            for x in p {
                bin.extend(x.to_le_bytes());
            }
        }
        bin.push(4);
        for v in 0..4i32 {
            bin.extend(v.to_le_bytes());
        }
        let binary = dir.join("curiomesh_test_binary.ply");
        fs::write(&binary, bin).unwrap();
        let (a, b) = (read(&ascii).unwrap(), read(&binary).unwrap());
        assert_eq!(a.points, b.points);
        assert_eq!(a.flat, vec![0, 1, 2, 3]);
        assert_eq!(b.flat, vec![0, 1, 2, 3]);
    }

    #[test]
    fn obj_uvs_are_per_corner_and_survive_weld() {
        let dir = std::env::temp_dir().join("curiomesh_test_uv_read");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("m.mtl"), "newmtl skin\nmap_Kd tex/skin.png\n").unwrap();
        // Two triangles sharing an edge whose UVs differ on each side (a seam), and vertex 4 a copy of vertex 2.
        fs::write(dir.join("m.obj"), "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvt 0.5 0.5\nvt 0.75 0.75\nusemtl skin\nf 1/1 2/2 3/3\nf 2/4 4/5 5/3\n").unwrap();
        let mesh = weld(&read(&dir.join("m.obj")).unwrap());
        assert_eq!(mesh.flat, vec![0, 1, 2, 1, 3, 2]);
        assert_eq!(mesh.uv, vec![[0., 0.], [1., 0.], [0., 1.], [0.5, 0.5], [0.75, 0.75], [0., 1.]]);
        assert!(matches!(&mesh.textures[0], Some(Texture::File(p)) if p.ends_with("tex/skin.png")));
    }

    #[test]
    fn weld_joins_split_vertices() {
        let mesh = Mesh { points: vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0.], indptr: vec![0, 3, 6], flat: vec![0, 1, 2, 3, 5, 4], material: vec![0, 0], ..Default::default() };
        let welded = weld(&mesh);
        assert_eq!(welded.points.len(), 12);
        assert_eq!(welded.flat, vec![0, 1, 2, 1, 3, 2]);
    }
}
