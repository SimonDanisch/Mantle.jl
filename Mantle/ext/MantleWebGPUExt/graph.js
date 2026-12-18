// Runs the graph `Mantle.export!` wrote, on Mantle's WebGPU executor, without Julia.
//
//     const sam = await loadGraph("sam2/", { onProgress })
//     sam.run({ image, encode })              // returns at once
//     sam.run({ points, encode })             // inputs left out keep their values
//     const masks = await sam.fetch("masks")
//
// An export holds one bake per adapter it was made on. The first bake this page's
// adapter supports is loaded: its heaps, sized to what the graph uses, its buffers,
// pipelines and recordings, then the heaps' contents. A run writes the given inputs
// and submits the work of the exported run, prepared at load. Which parts of the
// graph do work is decided on the GPU, by the gates the graph reads from its inputs.

import * as webgpu from "./executor.js";

const TYPES = {
    Float64: Float64Array, Float32: Float32Array, Float16: globalThis.Float16Array ?? Uint16Array,
    Int64: BigInt64Array, UInt64: BigUint64Array, Int32: Int32Array, UInt32: Uint32Array,
    Int16: Int16Array, UInt16: Uint16Array, Int8: Int8Array, UInt8: Uint8Array,
};

// A file of the export. The export writes them gzipped; a server may have inflated one already.
async function fetchBytes(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
    const inflated = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Uint8Array(await new Response(inflated).arrayBuffer());
}

async function fetchJSON(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return response.json();
}

// `value` with every `{"$file": name}` replaced by the bytes of that file.
async function revive(value, load) {
    if (Array.isArray(value)) return Promise.all(value.map(x => revive(x, load)));
    if (value === null || typeof value !== "object") return value;
    const keys = Object.keys(value);
    if (keys.length === 1 && keys[0] === "$file") return load(value.$file);
    const entries = await Promise.all(keys.map(async k => [k, await revive(value[k], load)]));
    return Object.fromEntries(entries);
}

// The bytes `source` names: a range of a file, or of a member of a gzip tar archive,
// which is unpacked once into the origin's private file system and read from there.
async function sourceBytes({ url, start, size, archive }, base, archives) {
    const where = new URL(url, base);
    if (archive) {
        let member = archives.get(where.href);
        if (member === undefined) archives.set(where.href, member = unpack(where, archive));
        const { file, start: at, length } = await member;
        if (start + size > length) throw new RangeError(`${archive.member} holds ${length} bytes, not ${start + size}`);
        return new Uint8Array(await file.slice(at + start, at + start + size).arrayBuffer());
    }
    const last = start + size - 1;
    const response = await fetch(where, { headers: { Range: `bytes=${start}-${last}` } });
    if (response.status !== 206) throw new Error(`${where}: HTTP ${response.status} for bytes ${start}-${last}`);
    return new Uint8Array(await response.arrayBuffer());
}

async function unpack(url, archive) {
    const directory = await navigator.storage.getDirectory();
    const entry = await directory.getFileHandle(archive.sha256 + ".tar", { create: true });
    const cached = await tarMember(await entry.getFile(), archive);
    if (cached) return cached;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    await response.body.pipeThrough(new DecompressionStream("gzip")).pipeTo(await entry.createWritable());
    const member = await tarMember(await entry.getFile(), archive);
    if (member === null) throw new Error(`${url} has no member ${archive.member} of ${archive.member_size} bytes`);
    return member;
}

// Where `member` of `archive` starts in the tar `file`, or null.
async function tarMember(file, { member, member_size }) {
    const decoder = new TextDecoder();
    const field = bytes => decoder.decode(bytes).replace(/\0.*$/s, "").trim();
    for (let offset = 0; offset + 512 <= file.size;) {
        const header = new Uint8Array(await file.slice(offset, offset + 512).arrayBuffer());
        const name = field(header.subarray(0, 100));
        const size = field(header.subarray(124, 136));
        if (!name || !/^[0-7]+$/.test(size)) return null;
        const length = Number.parseInt(size, 8);
        const start = offset + 512;
        if (start + length > file.size) return null;
        if (name.replace(/^\.\//, "") === member && length === member_size && [0, 48].includes(header[156])) {
            return { file, start, length };
        }
        offset = start + Math.ceil(length / 512) * 512;
    }
    return null;
}

async function sha256(bytes) {
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
}

// A part of the heaps' contents: a file of the export, or bytes of a source, checked.
async function partBytes(part, base, files, archives) {
    if (part.file) return fetchBytes(new URL(part.file, files));
    const bytes = await sourceBytes(part.source, base, archives);
    if (bytes.byteLength !== part.size || await sha256(bytes) !== part.sha256) {
        throw new Error(`Bytes ${part.source.start} to ${part.source.start + part.size} of ${part.source.url} are not the exported ones`);
    }
    return bytes;
}

function bytesOf(name, value, slot) {
    const bytes = ArrayBuffer.isView(value) ? new Uint8Array(value.buffer, value.byteOffset, value.byteLength) :
        value instanceof ArrayBuffer ? new Uint8Array(value) : null;
    if (bytes === null) throw new TypeError(`Input ${name} must be a typed array or an ArrayBuffer`);
    if (bytes.byteLength !== slot.size) {
        throw new RangeError(`Input ${name} takes ${slot.size} bytes (${slot.type} ${slot.dims.join("×")}), got ${bytes.byteLength}`);
    }
    return bytes;
}

// The first bake of `index` whose requirements the adapter meets, with a device opened for it.
async function openBake(index, power) {
    const failures = [];
    for (const bake of index.bakes) {
        try {
            const info = await webgpu.open(power, bake.requirements.features, null, true, bake.requirements);
            return { bake, info };
        } catch (error) {
            failures.push(`${bake.file}: ${error.message}`);
        }
    }
    throw new Error(`No bake of this graph runs on this GPU. ${failures.join(" ")}`);
}

// `files` is where the export's data files are, when they are not next to graph.json.
export async function loadGraph(url, { power = "high-performance", onProgress = () => {}, parallel = 4, files } = {}) {
    const base = new URL(url.endsWith("/") ? url : url + "/", globalThis.location?.href);
    const filesBase = files === undefined ? base : new URL(files.endsWith("/") ? files : files + "/", base);
    const archives = new Map();
    const index = await fetchJSON(new URL("graph.json", base));
    if (index.format !== "mantle-webgpu-graph" || index.version !== 1) {
        throw new Error(`${base}graph.json is not a Mantle graph export of version 1`);
    }
    const { bake: entry, info } = await openBake(index, power);
    const id = info.id;
    const fetched = new Map();
    const load = (name) => {
        let bytes = fetched.get(name);
        if (bytes === undefined) fetched.set(name, bytes = fetchBytes(new URL(name, filesBase)));
        return bytes;
    };
    const bake = await revive(await fetchJSON(new URL(entry.file, base)), load);
    try {
        for (const b of bake.buffers) {
            if (b.kind === "readback") {
                webgpu.createReadback(id, b.id, b.size);
            } else {
                webgpu.createBuffer(id, b.id, b.size);
                if (b.data) webgpu.writeBuffer(id, b.id, 0, b.data);
            }
        }
        webgpu.createHeaps(id, bake.heaps.ids, bake.heaps.sizes);
        const decoder = new TextDecoder("utf-8", { fatal: true });
        const sources = await Promise.all(bake.pipelines.map(async p => [p.id, p.digest, decoder.decode(await fetchBytes(new URL(p.shader, base)))]));
        const replies = await webgpu.createComputePipelines(id, sources);
        replies.forEach((reply, i) => {
            if (reply.ok) return;
            const messages = (reply.messages ?? []).map(m => `line ${m.line}:${m.column} ${m.message}`).join("; ");
            throw new Error(`Pipeline ${bake.pipelines[i].shader} was rejected: ${messages || JSON.stringify(reply)}`);
        });
        for (const [rid, commands] of Object.entries(bake.recordings)) webgpu.record(id, Number(rid), commands);
        let loaded = 0;
        const parts = [...bake.data];
        onProgress({ loaded, total: parts.length });
        const worker = async () => {
            for (let part = parts.shift(); part !== undefined; part = parts.shift()) {
                webgpu.writeBuffer(id, bake.heaps.ids[part.heap], part.offset, await partBytes(part, base, filesBase, archives));
                onProgress({ loaded: ++loaded, total: bake.data.length });
            }
        };
        await Promise.all(Array.from({ length: parallel }, worker));
        await finish(id);
    } catch (error) {
        webgpu.close(id, false);
        throw error;
    }
    return graphOf(id, info, bake);
}

async function finish(id) {
    const word = await webgpu.finish(id);
    if (word !== 0) throw new Error(`A kernel raised an exception (word ${word})`);
}

// The exported run as steps on the executor: its submissions prepared once, as
// `prepareGraph` handles, and the buffer writes between them.
function prepare(id, calls) {
    return calls.map(({ name, args }) => name === "writeBuffer" ? { write: args } :
        { graph: webgpu.prepareGraph(id, webgpu.submissionGraph(name, args)) });
}

function byName(slots, what) {
    const map = new Map(slots.map(slot => [slot.name, slot]));
    return (name) => {
        const slot = map.get(name);
        if (slot === undefined) throw new RangeError(`No ${what} ${name}; they are ${slots.map(s => s.name).join(", ")}`);
        return slot;
    };
}

function graphOf(id, info, bake) {
    const input = byName(bake.inputs, "input");
    const output = byName([...bake.outputs, ...bake.inputs], "output");
    const write = (slot, bytes) => webgpu.writeBuffer(id, slot.buffer, slot.offset, bytes);
    const steps = prepare(id, bake.calls);
    function submit() {
        for (const step of steps) {
            if (step.write) webgpu.writeBuffer(id, ...step.write);
            else webgpu.callGraph(step.graph);
        }
    }
    const empty = new Uint8Array(0);
    return {
        info, inputs: bake.inputs, outputs: bake.outputs,
        run(inputs = {}) {
            for (const [name, value] of Object.entries(inputs)) {
                const slot = input(name);
                write(slot, bytesOf(name, value, slot));
            }
            submit();
        },
        async fetch(name) {
            const slot = output(name);
            const bytes = await webgpu.readBuffer(id, slot.buffer, slot.offset, slot.size, [], bake.argbuffer, empty);
            const T = TYPES[slot.type];
            return T ? new T(bytes.buffer, bytes.byteOffset, bytes.byteLength / T.BYTES_PER_ELEMENT) : bytes;
        },
        finish: () => finish(id),
        close: () => webgpu.close(id, false),
        // Host imports for Wasm: inputs by their index in `inputs`, the bytes in
        // linear memory at `ptr`. Reading results stays with `fetch`, which waits
        // for the GPU.
        imports(memory) {
            return {
                write_input(index, ptr, len) {
                    const slot = bake.inputs[index];
                    if (slot === undefined) throw new RangeError(`No input ${index}`);
                    write(slot, bytesOf(slot.name, new Uint8Array(memory.buffer, Number(ptr), Number(len)), slot));
                },
                run: submit,
            };
        },
    };
}
