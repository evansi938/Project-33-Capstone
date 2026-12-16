# Code comes from the feature extraction step 3 from https://github.com/evansi938/Project-33-Capstone/blob/main/feature_extraction/extract_22.ipynb to ensure consistency with feature engineering process

import math
import os
import sys
from collections import Counter
from pathlib import Path

import angr
import torch
from capstone import (
    Cs, CS_ARCH_X86, CS_MODE_32, CS_MODE_64,
    CS_GRP_CALL, CS_GRP_IRET, CS_GRP_JUMP, CS_GRP_RET,
)
from capstone.x86_const import X86_OP_IMM, X86_OP_MEM
from torch_geometric.data import Data

move_opcodes = [
    "lea", "xchg", "bswap", "cbw", "cwde", "cdqe", "cwd", "cdq", "cqo",
    "lodsb", "lodsw", "lodsd", "lodsq", "stosb", "stosw", "stosd", "stosq",
]

arithmetic_opcodes = [
    "add", "adc", "sub", "sbb", "inc", "dec", "neg", "xadd", "mul", "imul",
    "div", "idiv", "fadd", "fsub", "fmul", "fdiv", "addps", "addpd", "addss",
    "addsd", "subps", "subpd", "subss", "subsd", "mulps", "mulpd", "mulss",
    "mulsd", "divps", "divpd", "divss", "divsd", "paddb", "paddw", "paddd",
    "paddq", "psubb", "psubw", "psubd", "psubq", "vaddps", "vaddpd",
    "vaddss", "vaddsd", "vsubps", "vsubpd", "vmulps", "vmulpd", "vdivps",
    "vdivpd",
]

bitwise_opcodes = [
    "and", "or", "xor", "not", "shl", "shr", "sal", "sar", "rol", "ror",
    "rcl", "rcr", "shld", "shrd", "rorx", "shlx", "shrx", "sarx", "bt",
    "btc", "btr", "bts", "andn", "pand", "pandn", "por", "pxor", "andps",
    "andpd", "orps", "orpd", "xorps", "xorpd", "vpand", "vpandn", "vpor",
    "vpxor", "vxorps", "vxorpd",
]

comparison_opcodes = [
    "cmp", "test", "comiss", "comisd", "ucomiss", "ucomisd", "ptest",
    "vptest", "cmpsb", "cmpsw", "cmpsd", "cmpsq", "scasb", "scasw", "scasd",
    "scasq", "cmpps", "cmppd", "cmpss", "pcmpeqb", "pcmpeqw", "pcmpeqd",
    "pcmpeqq",
]

conditional_jump_opcodes = [
    "loop", "loope", "loopne", "jcxz", "jecxz", "jrcxz", "xbegin",
]

unconditional_jump_opcodes = [
    "jmp", "ljmp",
]

stack_opcodes = [
    "push", "pushw", "pushf", "pushfd", "pushfq", "pusha", "pushaw",
    "pushal", "pop", "popw", "popf", "popfd", "popfq", "popa", "popaw",
    "popal", "enter", "leave",
]

system_opcodes = [
    "syscall", "sysenter", "sysret", "sysexit", "int", "int1", "int3",
    "into", "hlt", "cli", "sti", "cpuid", "rdtsc", "rdtscp", "rdmsr",
    "wrmsr", "ud2", "invlpg", "in", "out", "insb", "insw", "insd", "outsb",
    "outsw", "outsd",
]


string_opcodes = [
    "movsb", "movsw", "movsd", "movsq", "lodsb", "lodsw", "lodsd", "lodsq",
    "stosb", "stosw", "stosd", "stosq", "cmpsb", "cmpsw", "cmpsd", "cmpsq",
    "scasb", "scasw", "scasd", "scasq", "insb", "insw", "insd", "outsb",
    "outsw", "outsd",
]


# classify the instructions into 11 categories
def classify_instruction(instruction, opcode):
    # use Capstone groups for calls, returns and jumps
    # return category index, not the Capstone group ID
    if instruction.group(CS_GRP_CALL):
        return 6
    elif instruction.group(CS_GRP_RET) or instruction.group(CS_GRP_IRET):
        return 7
    elif opcode in unconditional_jump_opcodes:
        return 5
    elif instruction.group(CS_GRP_JUMP):
        return 4
    elif opcode.startswith(("mov", "cmov", "vmov")):
        return 0
    elif opcode in move_opcodes:
        return 0
    elif opcode in arithmetic_opcodes:
        return 1
    elif opcode in bitwise_opcodes:
        return 2
    elif opcode in comparison_opcodes:
        return 3
    elif opcode in conditional_jump_opcodes:
        return 4
    elif opcode in stack_opcodes:
        return 8
    elif opcode in system_opcodes:
        return 9
    else:
        return 10


# calculate the instruction proportions and operand counts
def calculate_instruction_and_operand_features(instructions):
    counts = [0] * 11
    immediate_count = 0
    memory_count = 0

    for instruction in instructions:
        # remove prefixes 
        words = instruction.mnemonic.split()
        opcode = words[-1]
        category = classify_instruction(instruction, opcode)
        counts[category] += 1

        # string instructions automatically access memory
        implicit_memory = opcode in string_opcodes

        # movsd and cmpsd also have floating-point versions
        # xmm identifies those versions, which can have explicit memory operands
        if opcode in ("movsd", "cmpsd"):
            if "xmm" in instruction.op_str:
                implicit_memory = False

        for operand in instruction.operands:
            # X86_OP_IMM represents an immediate operand in Capstone
            if operand.type == X86_OP_IMM:
                # exclude conditional jumps, unconditional jumps and calls
                if category not in (4, 5, 6):
                    immediate_count += 1

            # X86_OP_MEM represents a memory operand in Capstone
            if operand.type == X86_OP_MEM:
                if not implicit_memory:
                    memory_count += 1

    proportions = []
    for count in counts:
        proportion = count / len(instructions)
        proportions.append(proportion)

    proportions.append(immediate_count)
    proportions.append(memory_count)
    return proportions


# calculate entropy and byte similarity
def calculate_byte_features(raw_bytes):
    entropy = 0.0
    # Counter gives the frequency of each unique byte
    byte_counts = Counter(raw_bytes)
    for count in byte_counts.values():
        probability = count / len(raw_bytes)
        entropy = entropy - probability * math.log2(probability)

    features = [entropy]
    for distance in [1, 2, 4, 8]:
        # number of available byte pairs at this distance
        pairs = len(raw_bytes) - distance
        matches = 0
        for i in range(pairs):
            if raw_bytes[i] == raw_bytes[i + distance]:
                matches += 1

        if pairs > 0:
            similarity = matches / pairs
        else:
            similarity = 0.0
        features.append(similarity)

    return features


# disassemble the raw bytes and count the decoded bytes
def disassemble_block(disassembler, raw_bytes, address):
    instructions = []
    decoded_bytes = 0

    for instruction in disassembler.disasm(raw_bytes, address):
        # check if the next instruction starts where the last one ends
        if instruction.address != address + decoded_bytes:
            break
        if instruction.size <= 0:
            break
        # do not decode beyond the basic block
        if decoded_bytes + instruction.size > len(raw_bytes):
            break

        instructions.append(instruction)
        decoded_bytes += instruction.size

    return instructions, decoded_bytes


file_path = sys.argv[1]
label = int(sys.argv[2])
graph_path = Path(sys.argv[3])

project = angr.Project(file_path, auto_load_libs=False)

if project.arch.name == 'X86':
    mode = CS_MODE_32
elif project.arch.name == 'AMD64':
    mode = CS_MODE_64
else:
    raise ValueError('Unsupported architecture')

cfg = project.analyses.CFGFast()
# set the Capstone mode based on the architecture
disassembler = Cs(CS_ARCH_X86, mode)
# enable operand and instruction group information
disassembler.detail = True

rows = []
edges = []
node_ids = {}

for node in cfg.graph.nodes:
    # keep blocks belonging to the main executable
    if not project.loader.main_object.contains_addr(node.addr):
        continue
    if node.size is None or node.size <= 0:
        continue

    try:
        raw_bytes = project.loader.memory.load(node.addr, node.size)
    except (KeyError, ValueError):
        continue
    if len(raw_bytes) != node.size:
        continue

    # skip blocks that cannot be decoded completely
    instructions, decoded_bytes = disassemble_block(disassembler, raw_bytes, node.addr)
    if len(instructions) == 0:
        continue
    if decoded_bytes != len(raw_bytes):
        continue

    node_ids[node] = len(rows)
    # calculate the degrees later once we know which nodes are kept
    block_row = [len(raw_bytes), len(instructions), 0, 0]
    block_row += calculate_instruction_and_operand_features(instructions)
    block_row += calculate_byte_features(raw_bytes)
    rows.append(block_row)

for source, target in cfg.graph.edges():
    if source in node_ids and target in node_ids:
        source_id = node_ids[source]
        target_id = node_ids[target]
        edges.append([source_id, target_id])
        rows[source_id][3] += 1  # out-degree
        rows[target_id][2] += 1  # in-degree

if len(rows) == 0:
    raise ValueError('No fully decoded main executable blocks')

x = torch.tensor(rows, dtype=torch.float32)
if len(edges) > 0:
    edge_index = torch.tensor(edges, dtype=torch.long)
    edge_index = edge_index.t().contiguous()
else:
    edge_index = torch.empty((2, 0), dtype=torch.long)

y = torch.tensor([label], dtype=torch.long)
graph = Data(x=x, edge_index=edge_index, y=y)
# save to a temp file first in case the write is interrupted
temp_path = graph_path.with_suffix('.pt.tmp')
torch.save(graph, temp_path)
os.replace(temp_path, graph_path)

print(len(rows), 'nodes', len(edges), 'edges')