//! Just enough of the ONNX protobuf format to hand ONNX Runtime the pinned model with its
//! word-embedding table as external data in `model.onnx` itself. ONNX Runtime then maps
//! those pages of the file instead of copying the table into its own memory: about 366 MB
//! of each loaded model becomes clean page cache, shared by every model of the process and
//! of other processes, which the kernel can drop and read back.
//!
//! Everything except the table's tensor is copied byte for byte, so the graph, the other
//! weights and therefore every computed vector stay as they were.

/// A float tensor that is expected among the model's initializers, with its data inline.
pub struct Table {
    pub name: &'static str,
    pub dims: &'static [u64],
}

/// The word-embedding table of multilingual-e5-small: 250037 tokens × 384 dimensions.
pub const WORD_EMBEDDINGS: Table = Table { name: "embeddings.word_embeddings.weight", dims: &[250_037, 384] };

// Field numbers of the ONNX protobuf messages (onnx/onnx.proto3).
const MODEL_GRAPH: u64 = 7;
const GRAPH_INITIALIZER: u64 = 5;
const TENSOR_DIMS: u64 = 1;
const TENSOR_DATA_TYPE: u64 = 2;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW_DATA: u64 = 9;
const TENSOR_EXTERNAL_DATA: u64 = 13;
const TENSOR_DATA_LOCATION: u64 = 14;
const ENTRY_KEY: u64 = 1;
const ENTRY_VALUE: u64 = 2;
/// `TensorProto.DataType.FLOAT`.
const FLOAT: u64 = 1;
/// `TensorProto.DataLocation.EXTERNAL`.
const EXTERNAL: u64 = 1;
const VARINT: u64 = 0;
const LENGTH_DELIMITED: u64 = 2;

/// One field of a protobuf message: its number, wire type, value and whole encoding.
struct Field {
    number: u64,
    wire: u64,
    value: std::ops::Range<usize>,
    encoding: std::ops::Range<usize>,
}

fn varint(bytes: &[u8], position: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*position)?;
        *position += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 { return Some(value); }
    }
    None
}

fn put_varint(output: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        output.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn put_bytes(output: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    put_varint(output, number << 3 | LENGTH_DELIMITED);
    put_varint(output, bytes.len() as u64);
    output.extend_from_slice(bytes);
}

/// The fields of the message in `bytes[range]`, or None when they do not parse.
fn fields(bytes: &[u8], range: std::ops::Range<usize>) -> Option<Vec<Field>> {
    let mut output = Vec::new();
    let mut position = range.start;
    while position < range.end {
        let start = position;
        let key = varint(bytes, &mut position)?;
        let (number, wire) = (key >> 3, key & 7);
        let value = match wire {
            VARINT => { let first = position; varint(bytes, &mut position)?; first..position }
            1 => { position = position.checked_add(8)?; position - 8..position }
            LENGTH_DELIMITED => {
                let length = usize::try_from(varint(bytes, &mut position)?).ok()?;
                let first = position;
                position = position.checked_add(length)?;
                first..position
            }
            5 => { position = position.checked_add(4)?; position - 4..position }
            _ => return None,
        };
        if position > range.end { return None; }
        output.push(Field { number, wire, value, encoding: start..position });
    }
    Some(output)
}

/// The varints of a repeated integer field, packed or not.
fn integers(bytes: &[u8], fields: &[Field], number: u64) -> Option<Vec<u64>> {
    let mut values = Vec::new();
    for field in fields.iter().filter(|field| field.number == number) {
        let mut position = field.value.start;
        match field.wire {
            VARINT => values.push(varint(bytes, &mut position)?),
            LENGTH_DELIMITED => while position < field.value.end { values.push(varint(bytes, &mut position)?) },
            _ => return None,
        }
    }
    Some(values)
}

/// `model` with the raw data of `table` replaced by a reference to the same bytes of the
/// file `location` (the file `model` was read from), or why the model does not have the
/// expected layout: the table missing or present twice, another shape or data type, data
/// that is not inline, misaligned for 4-byte floats, or a message that does not parse.
pub fn external_table(model: &[u8], location: &str, table: &Table) -> Result<Vec<u8>, String> {
    let top = fields(model, 0..model.len()).ok_or("the model is not a protobuf message")?;
    let graphs: Vec<&Field> = top.iter().filter(|field| field.number == MODEL_GRAPH).collect();
    let [graph] = graphs.as_slice() else { return Err(format!("expected one graph, found {}", graphs.len())) };
    if graph.wire != LENGTH_DELIMITED { return Err("the graph is not a message".into()); }
    let graph_fields = fields(model, graph.value.clone()).ok_or("the graph does not parse")?;
    let mut found = None;
    for (index, field) in graph_fields.iter().enumerate() {
        if field.number != GRAPH_INITIALIZER || field.wire != LENGTH_DELIMITED { continue; }
        let tensor = fields(model, field.value.clone()).ok_or("an initializer does not parse")?;
        let named = tensor.iter().any(|part| part.number == TENSOR_NAME && part.wire == LENGTH_DELIMITED && &model[part.value.clone()] == table.name.as_bytes());
        if !named { continue; }
        if found.is_some() { return Err(format!("{} appears twice", table.name)); }
        found = Some((index, tensor));
    }
    let (index, tensor) = found.ok_or_else(|| format!("{} not found", table.name))?;
    if integers(model, &tensor, TENSOR_DIMS).as_deref() != Some(table.dims) { return Err(format!("{} has another shape", table.name)); }
    if integers(model, &tensor, TENSOR_DATA_TYPE).as_deref() != Some(&[FLOAT][..]) { return Err(format!("{} is not a float tensor", table.name)); }
    if tensor.iter().any(|part| matches!(part.number, TENSOR_EXTERNAL_DATA | TENSOR_DATA_LOCATION)) {
        return Err(format!("{} is already external", table.name));
    }
    let raw: Vec<&Field> = tensor.iter().filter(|part| part.number == TENSOR_RAW_DATA).collect();
    let [raw] = raw.as_slice() else { return Err(format!("{} has no single inline data field", table.name)) };
    let length = table.dims.iter().product::<u64>() * 4;
    if raw.wire != LENGTH_DELIMITED || raw.value.len() as u64 != length { return Err(format!("{} has {} data bytes, expected {length}", table.name, raw.value.len())); }
    if raw.value.start % 4 != 0 { return Err(format!("{} data is not 4-byte aligned in the file", table.name)); }

    let mut replacement = Vec::new();
    for part in tensor.iter().filter(|part| part.number != TENSOR_RAW_DATA) { replacement.extend_from_slice(&model[part.encoding.clone()]); }
    for (key, value) in [("location", location.to_owned()), ("offset", raw.value.start.to_string()), ("length", length.to_string())] {
        let mut entry = Vec::new();
        put_bytes(&mut entry, ENTRY_KEY, key.as_bytes());
        put_bytes(&mut entry, ENTRY_VALUE, value.as_bytes());
        put_bytes(&mut replacement, TENSOR_EXTERNAL_DATA, &entry);
    }
    put_varint(&mut replacement, TENSOR_DATA_LOCATION << 3 | VARINT);
    put_varint(&mut replacement, EXTERNAL);

    let mut new_graph = Vec::with_capacity(graph.value.len() - raw.value.len() + replacement.len());
    for (position, field) in graph_fields.iter().enumerate() {
        if position == index { put_bytes(&mut new_graph, GRAPH_INITIALIZER, &replacement); } else { new_graph.extend_from_slice(&model[field.encoding.clone()]); }
    }
    let mut output = Vec::with_capacity(model.len() - raw.value.len() + replacement.len());
    for field in &top {
        if field.number == MODEL_GRAPH { put_bytes(&mut output, MODEL_GRAPH, &new_graph); } else { output.extend_from_slice(&model[field.encoding.clone()]); }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: Table = Table { name: "embeddings.word_embeddings.weight", dims: &[3, 2] };

    fn tensor(name: &str, dims: &[u64], data_type: u64, raw: &[u8], packed: bool) -> Vec<u8> {
        let mut tensor = Vec::new();
        if packed {
            let mut values = Vec::new();
            for dim in dims { put_varint(&mut values, *dim); }
            put_bytes(&mut tensor, TENSOR_DIMS, &values);
        } else {
            for dim in dims { put_varint(&mut tensor, TENSOR_DIMS << 3 | VARINT); put_varint(&mut tensor, *dim); }
        }
        put_varint(&mut tensor, TENSOR_DATA_TYPE << 3 | VARINT);
        put_varint(&mut tensor, data_type);
        put_bytes(&mut tensor, TENSOR_NAME, name.as_bytes());
        put_bytes(&mut tensor, TENSOR_RAW_DATA, raw);
        tensor
    }

    fn table_data() -> Vec<u8> { (1..=24).collect() }

    /// A model with a node, another initializer before `initializers` and trailing fields;
    /// the producer name is padded until the table's data starts `shift` bytes after a
    /// multiple of 4.
    fn model(initializers: &[Vec<u8>], shift: usize) -> Vec<u8> {
        for padding in 0..8 {
            let mut graph = Vec::new();
            put_bytes(&mut graph, 1, b"a node");
            put_bytes(&mut graph, GRAPH_INITIALIZER, &tensor("other", &[2], FLOAT, &[9; 8], false));
            for initializer in initializers { put_bytes(&mut graph, GRAPH_INITIALIZER, initializer); }
            put_bytes(&mut graph, 2, b"graph name");
            let mut model = Vec::new();
            put_varint(&mut model, 1 << 3 | VARINT);
            put_varint(&mut model, 8);
            put_bytes(&mut model, 2, &vec![b'p'; 1 + padding]);
            put_bytes(&mut model, MODEL_GRAPH, &graph);
            put_bytes(&mut model, 8, b"opset");
            // The first 20 bytes, with which the shortened table of a refusal case starts too.
            let data = &table_data()[..20];
            match model.windows(data.len()).position(|window| window == data) {
                Some(offset) if offset % 4 == shift => return model,
                None => return model,
                _ => {}
            }
        }
        unreachable!()
    }

    fn field(fields: &[Field], number: u64) -> Vec<&Field> {
        fields.iter().filter(|field| field.number == number).collect()
    }

    #[test]
    fn moves_only_the_table_data_out_of_the_model() {
        for packed in [false, true] {
            let original = model(&[tensor(TABLE.name, TABLE.dims, FLOAT, &table_data(), packed)], 0);
            let offset = original.windows(24).position(|window| window == table_data()).unwrap();
            let rewritten = external_table(&original, "model.onnx", &TABLE).unwrap();
            let top = fields(&rewritten, 0..rewritten.len()).unwrap();
            let original_top = fields(&original, 0..original.len()).unwrap();
            assert_eq!(top.len(), original_top.len());
            for (new, old) in top.iter().zip(&original_top) {
                if new.number != MODEL_GRAPH { assert_eq!(&rewritten[new.encoding.clone()], &original[old.encoding.clone()]); }
            }
            let graph = field(&top, MODEL_GRAPH)[0];
            let graph_fields = fields(&rewritten, graph.value.clone()).unwrap();
            let original_graph = fields(&original, field(&original_top, MODEL_GRAPH)[0].value.clone()).unwrap();
            assert_eq!(graph_fields.len(), original_graph.len());
            let initializers = field(&graph_fields, GRAPH_INITIALIZER);
            assert_eq!(&rewritten[initializers[0].encoding.clone()], &original[field(&original_graph, GRAPH_INITIALIZER)[0].encoding.clone()]);
            let table = fields(&rewritten, initializers[1].value.clone()).unwrap();
            assert!(field(&table, TENSOR_RAW_DATA).is_empty());
            assert_eq!(integers(&rewritten, &table, TENSOR_DIMS).unwrap(), TABLE.dims);
            assert_eq!(&rewritten[field(&table, TENSOR_NAME)[0].value.clone()], TABLE.name.as_bytes());
            assert_eq!(integers(&rewritten, &table, TENSOR_DATA_LOCATION).unwrap(), [EXTERNAL]);
            let entries: Vec<(String, String)> = field(&table, TENSOR_EXTERNAL_DATA).iter().map(|entry| {
                let parts = fields(&rewritten, entry.value.clone()).unwrap();
                let text = |number| String::from_utf8(rewritten[field(&parts, number)[0].value.clone()].to_vec()).unwrap();
                (text(ENTRY_KEY), text(ENTRY_VALUE))
            }).collect();
            assert_eq!(entries, [("location".into(), "model.onnx".into()), ("offset".into(), offset.to_string()), ("length".into(), "24".into())]);
            assert_eq!(&original[offset..offset + 24], table_data());
        }
    }

    #[test]
    fn refuses_models_laid_out_otherwise() {
        let good = tensor(TABLE.name, TABLE.dims, FLOAT, &table_data(), false);
        // Aligned, so that the alignment check does not refuse it in the length check's place.
        let short = &table_data()[..20];
        let short_model = model(&[tensor(TABLE.name, TABLE.dims, FLOAT, short, false)], 0);
        assert_eq!(short_model.windows(20).position(|window| window == short).unwrap() % 4, 0);
        let mut two_graphs = model(std::slice::from_ref(&good), 0);
        let copy = two_graphs.clone();
        two_graphs.extend_from_slice(&copy);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("not found", model(&[], 0)),
            ("appears twice", model(&[good.clone(), good.clone()], 0)),
            ("another shape", model(&[tensor(TABLE.name, &[2, 3, 1], FLOAT, &table_data(), false)], 0)),
            ("not a float tensor", model(&[tensor(TABLE.name, TABLE.dims, 7, &table_data(), false)], 0)),
            ("has 20 data bytes, expected 24", short_model),
            ("not 4-byte aligned", model(std::slice::from_ref(&good), 2)),
            ("already external", model(&[{ let mut tensor = good.clone(); put_varint(&mut tensor, TENSOR_DATA_LOCATION << 3 | VARINT); put_varint(&mut tensor, EXTERNAL); tensor }], 0)),
            ("no single inline data field", model(&[{ let mut tensor = good.clone(); put_bytes(&mut tensor, TENSOR_RAW_DATA, &table_data()); tensor }], 0)),
            ("not a protobuf message", vec![0xff; 64]),
            ("expected one graph, found 0", Vec::new()),
            ("expected one graph, found 2", two_graphs),
        ];
        for (reason, bytes) in cases {
            let error = external_table(&bytes, "model.onnx", &TABLE).unwrap_err();
            assert!(error.contains(reason), "expected {reason:?}, got {error:?}");
        }
    }

    #[test]
    fn never_panics_on_truncated_or_corrupted_models() {
        let good = model(&[tensor(TABLE.name, TABLE.dims, FLOAT, &table_data(), false)], 0);
        assert!(external_table(&good, "model.onnx", &TABLE).is_ok());
        for length in 0..good.len() { let _ = external_table(&good[..length], "model.onnx", &TABLE); }
        for index in 0..good.len() {
            let mut corrupted = good.clone();
            corrupted[index] ^= 0xa5;
            let _ = external_table(&corrupted, "model.onnx", &TABLE);
        }
    }
}
