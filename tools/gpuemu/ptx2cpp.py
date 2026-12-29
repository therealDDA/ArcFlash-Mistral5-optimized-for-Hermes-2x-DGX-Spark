#!/usr/bin/env python3
"""Translate one PTX unit (module declarations plus one .entry) into a C++ function for gpuemu.

usage: ptx2cpp.py in.ptx out.cpp [--map out.map]
       ptx2cpp.py --check module.ptx...      translate every entry, print unsupported opcodes and exit 1 if any

Every PTX instruction becomes one C++ statement that calls a helper in emu_rt.h. An instruction (or a qualifier)
that is not known is a hard error: the translator never guesses and never drops anything silently.
"""
import re
import struct
import sys


class Unsupported(Exception):
    pass


TSIZE = {'b8': 1, 'u8': 1, 's8': 1, 'b16': 2, 'u16': 2, 's16': 2, 'f16': 2, 'bf16': 2, 'b32': 4, 'u32': 4, 's32': 4,
         'f32': 4, 'b64': 8, 'u64': 8, 's64': 8, 'f64': 8, 'f16x2': 4, 'bf16x2': 4, 'b128': 16}
CACHE = {'ca', 'cg', 'cs', 'lu', 'cv', 'wb', 'wt', 'nc'}
SPACES = {'global', 'shared', 'local', 'param', 'const', 'shared::cta', 'param::entry'}
FLOATT = {'f32', 'f64'}

SREG = {
    '%tid.x': 't->tid[0]', '%tid.y': 't->tid[1]', '%tid.z': 't->tid[2]',
    '%ctaid.x': 't->c->ctaid[0]', '%ctaid.y': 't->c->ctaid[1]', '%ctaid.z': 't->c->ctaid[2]',
    '%ntid.x': 't->c->ntid[0]', '%ntid.y': 't->c->ntid[1]', '%ntid.z': 't->c->ntid[2]',
    '%nctaid.x': 't->c->nctaid[0]', '%nctaid.y': 't->c->nctaid[1]', '%nctaid.z': 't->c->nctaid[2]',
    '%laneid': 't->lane', '%warpid': 't->w->id', '%nwarpid': 't->c->nwarp',
    '%lanemask_eq': '(1u << t->lane)', '%lanemask_lt': '((1u << t->lane) - 1u)',
    '%lanemask_le': '((2u << t->lane) - 1u)', '%lanemask_gt': '~((2u << t->lane) - 1u)',
    '%lanemask_ge': '~((1u << t->lane) - 1u)', '%WARP_SZ': '32u', 'WARP_SZ': '32u',
}


def strip_comments(s):
    s = re.sub(r'/\*.*?\*/', ' ', s, flags=re.S)
    return re.sub(r'//[^\n]*', '', s)


def split_top(s, sep=','):
    out, d, cur = [], 0, ''
    for ch in s:
        if ch in '{[(':
            d += 1
        elif ch in '}])':
            d -= 1
        if ch == sep and d == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def align_up(x, a):
    return (x + a - 1) // a * a


def cname(s):
    return re.sub(r'[^A-Za-z0-9_]', '_', s)


class Entry:
    def __init__(self, decls, header, body, extra_attrs):
        self.decls, self.header, self.body = decls, header, body
        self.attrs = extra_attrs
        self.regs = {}       # name -> [cname, bits, isfloat]
        self.shared = {}     # sym -> offset
        self.dyn = {}        # sym
        self.gvars = {}      # sym -> index
        self.gvar_defs = {}
        self.locals = {}     # depot sym -> (size, align)
        self.params = {}     # sym -> offset
        self.param_list = []
        self.out = []
        self.maptext = []
        self.pc = 0
        self.coop = False
        self.used_regs = set()
        self.soft_ftz = False
        self.call_params = {}
        self.branch_tables = {}

    # ---- declarations ------------------------------------------------------------------------------------
    def parse_params(self, text):
        off = 0
        for p in split_top(text):
            m = re.match(r'\.param\s+(?:\.align\s+(\d+)\s+)?\.(\w+)((?:\s+\.\w+(?:\s+\d+)?)*)\s+([\w$]+)(?:\[(\d+)\])?$', p)
            if not m:
                raise Unsupported('param declaration: ' + p)
            sz = TSIZE[m[2]] * (int(m[5]) if m[5] else 1)
            al = int(m[1]) if m[1] else TSIZE[m[2]]
            off = align_up(off, al)
            self.params[m[4]] = off
            self.param_list.append((off, sz))
            off += sz
        self.param_bytes = off

    def parse_var(self, st, where):
        """.shared/.global/.const/.local variable declaration"""
        ext = '.extern' in st.split('=')[0]
        body, _, init = st.partition('=')
        body = body.strip()
        toks = body.split()
        space = None
        align = None
        typ = None
        i = 0
        name = None
        while i < len(toks):
            k = toks[i]
            if k in ('.extern', '.visible', '.weak', '.common', '.internal'):
                pass
            elif k in ('.shared', '.global', '.const', '.local'):
                space = k[1:]
            elif k == '.align':
                i += 1
                align = int(toks[i])
            elif k.startswith('.') and k[1:] in TSIZE:
                typ = k[1:]
            elif k.startswith('.attribute'):
                raise Unsupported('variable attribute: ' + st[:120])
            else:
                name = ' '.join(toks[i:])
                break
            i += 1
        m = re.match(r'^([\w$.]+)\s*((?:\[\s*\d*\s*\])*)$', name)
        if not m or typ is None:
            raise Unsupported('variable declaration: ' + st[:160])
        dims = re.findall(r'\[\s*(\d*)\s*\]', m[2])
        n = 1
        unsized = False
        for d in dims:
            if d == '':
                unsized = True
            else:
                n *= int(d)
        size = TSIZE[typ] * n
        align = align or TSIZE[typ]
        nm = m[1]
        if space == 'shared':
            if ext or unsized:
                self.dyn[nm] = align
            else:
                self.sh_off = align_up(self.sh_off, align)
                self.shared[nm] = self.sh_off
                self.sh_off += size
        elif space in ('global', 'const'):
            data = b''
            if init.strip():
                vals = re.findall(r'[^\s{},]+', init)
                for v in vals:
                    if typ in FLOATT:
                        mm = re.match(r'0[fF]([0-9a-fA-F]{8})$|0[dD]([0-9a-fA-F]{16})$', v)
                        if not mm:
                            raise Unsupported('initializer ' + v)
                        data += struct.pack('<I', int(mm[1], 16)) if mm[1] else struct.pack('<Q', int(mm[2], 16))
                    else:
                        if not re.match(r'^-?(0[xX][0-9a-fA-F]+|\d+)U?$', v):
                            raise Unsupported('symbolic initializer ' + v)
                        x = int(v.rstrip('U'), 0) & ((1 << (8 * TSIZE[typ])) - 1)
                        data += x.to_bytes(TSIZE[typ], 'little')
            if unsized:
                size = len(data)
            self.gvar_defs[nm] = (size, align, space == 'const', data)
        elif space == 'local':
            self.locals[nm] = (size, align)
        else:
            raise Unsupported('variable declaration: ' + st[:160])

    # ---- operands -----------------------------------------------------------------------------------------
    def reg(self, name):
        for sc in reversed(self.scopes):
            if name in sc:
                r = sc[name]
                self.used_regs.add(id(r))
                return r
        m = re.match(r'^(%[A-Za-z_$]+)(\d+)$', name)
        if m:
            for sc in reversed(self.scopes):
                fam = sc.get(('fam', m[1]))
                if fam:
                    r = [cname(name[1:]) + fam[1], fam[0], False, None]
                    sc[name] = r
                    self.allregs.append(r)
                    self.used_regs.add(id(r))
                    return r
        return None

    def imm_bits(self, s):
        """immediate -> (kind, python value) or None"""
        m = re.match(r'^0[fF]([0-9a-fA-F]{8})$', s)
        if m:
            return ('f32', int(m[1], 16))
        m = re.match(r'^0[dD]([0-9a-fA-F]{16})$', s)
        if m:
            return ('f64', int(m[1], 16))
        if re.match(r'^-?(0[xX][0-9a-fA-F]+|\d+)U?$', s):
            t = s.rstrip('U')
            neg = t.startswith('-')
            t = t.lstrip('-')
            v = int(t, 16) if t.lower().startswith('0x') else (int(t, 8) if re.match(r'^0[0-7]+$', t) else int(t))
            return ('int', -v if neg else v)
        m = re.match(r'^-?\d+\.\d*(?:[eE][-+]?\d+)?$', s)
        if m:
            return ('f64', struct.unpack('<Q', struct.pack('<d', float(s)))[0])
        return None

    def sym_expr(self, s):
        """address-of symbol, returned as (expr, bits)"""
        m = re.match(r'^([\w$.]+)(?:\s*\+\s*(-?\w+))?$', s)
        if not m:
            return None
        nm, off = m[1], int(m[2], 0) if m[2] else 0
        if nm in self.shared:
            return ('%du' % (self.shared[nm] + off), 'shared')
        if nm in self.dyn:
            return ('%du' % (self.dyn_off + off), 'shared')
        if nm in self.gvar_defs:
            if nm not in self.gvars:
                self.gvars[nm] = len(self.gvars)
            return ('((u64)emu_gvars[%d].addr + %dll)' % (self.gvars[nm], off), 'global')
        if nm in self.locals:
            return ('((u64)%s + %dll)' % (cname(nm), off), 'local')
        if nm in self.params:
            return ('((u64)P + %dll)' % (self.params[nm] + off), 'param')
        return None

    def raw(self, op):
        """integer-typed bits of a scalar operand, plus its width"""
        op = op.strip()
        r = self.reg(op)
        if r:
            if r[1] == 1:
                return (r[0], 1)
            if r[2]:
                return (('U(%s)' if r[1] == 32 else 'L(%s)') % r[0], r[1])
            return (r[0], r[1])
        if op == '%globaltimer':
            return ('emu_globaltimer_ns()', 64)
        if op in SREG:
            return (SREG[op], 32)
        im = self.imm_bits(op)
        if im:
            if im[0] == 'int':
                v = im[1]
                return ('%dll' % v if -(1 << 63) <= v < (1 << 63) else '%dull' % v, 0)
            if im[0] == 'f32':
                return ('0x%08xu' % im[1], 32)
            return ('0x%016xull' % im[1], 64)
        sy = self.sym_expr(op)
        if sy:
            return (sy[0], 32 if sy[1] == 'shared' else 64)
        if op == '%SP' or op == '%SPL':
            raise Unsupported('stack register ' + op)
        raise Unsupported('operand ' + op)

    def isrc(self, op, typ):
        """operand read as integer/bit type typ (u8..u64, s8..s64, b8..b64)"""
        n = TSIZE[typ] * 8
        c = ('s%d' if typ[0] == 's' else 'u%d') % n
        e, w = self.raw(op)
        if w == n and typ[0] != 's':
            return e
        return '(%s)(%s)' % (c, e)

    def fsrc(self, op, typ):
        op = op.strip()
        r = self.reg(op)
        b = TSIZE[typ] * 8
        if r:
            if r[1] != b:
                raise Unsupported('float operand width %s for %s' % (op, typ))
            return r[0] if r[2] else ('F(%s)' if b == 32 else 'D(%s)') % r[0]
        im = self.imm_bits(op)
        if not im:
            raise Unsupported('float operand ' + op)
        if typ == 'f32':
            if im[0] == 'f64':
                v = struct.unpack('<d', struct.pack('<Q', im[1]))[0]
                bits = struct.unpack('<I', struct.pack('<f', v))[0]
            elif im[0] == 'f32':
                bits = im[1]
            else:
                bits = struct.unpack('<I', struct.pack('<f', float(im[1])))[0]
            return 'F(0x%08xu)' % bits
        if im[0] == 'f32':
            raise Unsupported('f32 immediate for f64 operand')
        bits = im[1] if im[0] == 'f64' else struct.unpack('<Q', struct.pack('<d', float(im[1])))[0]
        return 'D(0x%016xull)' % bits

    def psrc(self, op):
        op = op.strip()
        neg = op.startswith('!')
        op = op.lstrip('!')
        r = self.reg(op)
        if r:
            if r[1] != 1:
                raise Unsupported('predicate operand ' + op)
            return ('!' if neg else '') + r[0]
        if op in ('0', '1', '-1', 'true', 'false'):
            v = op not in ('0', 'false')
            return '%d' % (v != neg)
        raise Unsupported('predicate operand ' + op)

    def setp_(self, op, expr):
        if op == '_':
            return ''
        r = self.reg(op)
        if not r or r[1] != 1:
            raise Unsupported('predicate destination ' + op)
        return '%s = %s;' % (r[0], expr)

    def set(self, op, expr, typ):
        """assign expression of C type for `typ` to a destination register (sign/zero extension to wider registers)"""
        op = op.strip()
        if op == '_':
            return '(void)(%s);' % expr
        r = self.reg(op)
        if not r:
            raise Unsupported('destination ' + op)
        n = TSIZE[typ] * 8
        nm, w, isf = r[0], r[1], r[2]
        if typ in FLOATT:
            if w != n:
                raise Unsupported('float destination width ' + op)
            return '%s = %s;' % (nm, expr if isf else ('U(%s)' if n == 32 else 'L(%s)') % expr)
        if isf:
            if n != w:
                expr = '(%s)(%s)(%s)' % ('u%d' % w, ('s%d' if typ[0] == 's' else 'u%d') % n, expr)
            return '%s = %s((u%d)(%s));' % (nm, 'F' if w == 32 else 'D', w, expr)
        if n > w:
            raise Unsupported('destination %s narrower than %s' % (op, typ))
        if typ[0] == 's' and n < w:
            return '%s = (u%d)(s%d)(s%d)(%s);' % (nm, w, w, n, expr)
        return '%s = (u%d)(u%d)(%s);' % (nm, w, n, expr)

    def vec(self, op):
        op = op.strip()
        if op.startswith('{'):
            return split_top(op[1:-1])
        return [op]

    def addr(self, op, space):
        op = op.strip()
        assert op[0] == '[' and op[-1] == ']', op
        a = op[1:-1].strip()
        m = re.match(r'^(%[\w$]+)(?:\s*\+\s*(-?\w+))?$', a)
        if m:
            e, w = self.raw(m[1])
            off = int(m[2], 0) if m[2] else 0
            if space == 'shared':
                return '(u32)(%s) + (u32)%d' % (e, off) if off else '(u32)(%s)' % e
            if w == 32:
                e = '(u64)(%s)' % e
            return '%s + (u64)%dll' % (e, off) if off else e
        sy = self.sym_expr(a)
        if sy:
            if space == 'generic' and sy[1] == 'shared':
                raise Unsupported('generic access through a shared symbol')
            return sy[0]
        im = self.imm_bits(a)
        if im and im[0] == 'int':
            return '%d%s' % (im[1], 'u' if space == 'shared' else 'ull')
        raise Unsupported('address ' + op)

    # ---- instruction translation -----------------------------------------------------------------------------
    def ins(self, opc, ops):
        parts = opc.split('.')
        # keep a::b qualifiers intact (split('.') already does) ; bare opcode is parts[0]
        op, mods = parts[0], parts[1:]
        fn = getattr(self, 'op_' + op, None)
        if not fn:
            raise Unsupported('opcode ' + opc)
        return fn(opc, mods, ops)

    @staticmethod
    def take(mods, *names):
        for n in names:
            if n in mods:
                mods.remove(n)
                return n
        return None

    def done(self, opc, mods):
        if mods:
            raise Unsupported('qualifier .%s in %s' % ('.'.join(mods), opc))

    def arith2(self, opc, mods, ops, iop, fop, packed=None):
        ftz = self.take(mods, 'ftz')
        sat = self.take(mods, 'sat')
        rnd = self.take(mods, 'rn', 'rz', 'rm', 'rp')
        approx = self.take(mods, 'approx')
        full = self.take(mods, 'full')
        lo = self.take(mods, 'lo')
        typ = mods.pop() if mods else None
        self.done(opc, mods)
        d, a, b = ops
        if typ in FLOATT:
            z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
            x, y = z(self.fsrc(a, typ)), z(self.fsrc(b, typ))
            if rnd in ('rz', 'rm', 'rp'):
                f = {'+': 'add', '-': 'add', '*': 'mul'}[fop] + ('f' if typ == 'f32' else 'd') + '_r'
                e = '%s(%s, %s%s, %d)' % (f, x, '-' if fop == '-' else '', y, {'rp': 1, 'rm': 2, 'rz': 3}[rnd])
            else:
                e = '(%s %s %s)' % (x, fop, y)
            e = z(e)
            if sat:
                e = ('satf(%s)' if typ == 'f32' else 'satd(%s)') % e
            return self.set(d, e, typ)
        if typ in ('bf16x2', 'f16x2'):
            if rnd not in (None, 'rn') or sat or ftz or not packed:
                raise Unsupported(opc)
            y = self.isrc(b, 'b32')
            if fop == '-':
                y = '(%s) ^ NEG2' % y
            return self.set(d, '%s_%s(%s, %s)' % (packed, typ, self.isrc(a, 'b32'), y), 'b32')
        if ftz or rnd or approx or full or typ not in TSIZE:
            raise Unsupported(opc)
        n = TSIZE[typ] * 8
        if sat:
            if typ != 's32':
                raise Unsupported(opc)
            return self.set(d, 'clampi<s32, s64>((s64)%s %s (s64)%s)' % (self.isrc(a, typ), iop, self.isrc(b, typ)), typ)
        ct = 'u%d' % n
        return self.set(d, '(%s)((%s)%s %s (%s)%s)' % (ct, ct, self.isrc(a, 'u%d' % n), iop, ct, self.isrc(b, 'u%d' % n)), typ)

    def op_add(self, opc, m, o):
        return self.arith2(opc, m, o, '+', '+', 'add')

    def op_sub(self, opc, m, o):
        return self.arith2(opc, m, o, '-', '-', 'add')

    def op_mul(self, opc, m, o):
        if m[-1][0] in 'us' and 'x2' not in m[-1]:
            return self.imul(opc, m, o, None)
        return self.arith2(opc, m, o, '*', '*', 'mul')

    def imul(self, opc, m, o, addend):
        typ = m.pop()
        k = self.take(m, 'lo', 'hi', 'wide')
        self.done(opc, m)
        n = TSIZE[typ] * 8
        sg = typ[0]
        a, b = self.isrc(o[1], typ), self.isrc(o[2], typ)
        if k == 'wide':
            if n == 64:
                raise Unsupported(opc)
            w = '%s%d' % (sg, 2 * n)
            e = '(%s)%s * (%s)%s' % (w, a, w, b)
            if addend is not None:
                e = '(u%d)(%s) + (u%d)%s' % (2 * n, e, 2 * n, self.isrc(addend, 'u%d' % (2 * n)))
            return self.set(o[0], e, w)
        if k == 'lo':
            e = '(u%d)((u64)%s * (u64)%s)' % (n, a, b)
        elif k == 'hi':
            if n == 64:
                e = 'mulhi_%s64(%s, %s)' % (sg, a, b)
            else:
                w = '%s%d' % (sg, 2 * n)
                e = '(%s%d)(((%s)%s * (%s)%s) >> %d)' % (sg, n, w, a, w, b, n)
        else:
            raise Unsupported(opc)
        if addend is not None:
            e = '(u%d)((u%d)%s + (u%d)%s)' % (n, n, e, n, self.isrc(addend, 'u%d' % n))
        return self.set(o[0], e, typ)

    def op_mad(self, opc, m, o):
        if m[-1] in FLOATT:
            return self.op_fma(opc, m, o)
        return self.imul(opc, m, o, o[3])

    def op_fma(self, opc, m, o):
        typ = m.pop()
        ftz = self.take(m, 'ftz')
        sat = self.take(m, 'sat')
        rnd = self.take(m, 'rn', 'rz', 'rm', 'rp') or 'rn'
        self.done(opc, m)
        if typ in ('bf16x2', 'f16x2'):
            if rnd != 'rn' or sat or ftz:
                raise Unsupported(opc)
            return self.set(o[0], 'fma_%s(%s, %s, %s)' % (typ, *[self.isrc(x, 'b32') for x in o[1:4]]), 'b32')
        if typ not in FLOATT:
            raise Unsupported(opc)
        z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
        a, b, c = [z(self.fsrc(x, typ)) for x in o[1:4]]
        if rnd == 'rn':
            e = '__builtin_fma%s(%s, %s, %s)' % ('f' if typ == 'f32' else '', a, b, c)
        elif typ == 'f32':
            e = 'fmaf_r(%s, %s, %s, %d)' % (a, b, c, {'rp': 1, 'rm': 2, 'rz': 3}[rnd])
        else:
            raise Unsupported(opc)
        e = z(e)
        if sat:
            e = ('satf(%s)' if typ == 'f32' else 'satd(%s)') % e
        return self.set(o[0], e, typ)

    def op_div(self, opc, m, o):
        typ = m.pop()
        if typ in FLOATT:
            ftz = self.take(m, 'ftz')
            self.take(m, 'approx', 'full', 'rn')
            self.done(opc, m)
            z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
            return self.set(o[0], z('(%s / %s)' % (z(self.fsrc(o[1], typ)), z(self.fsrc(o[2], typ)))), typ)
        self.done(opc, m)
        return self.set(o[0], 'idiv<%s>(%s, %s)' % (typ, self.isrc(o[1], typ), self.isrc(o[2], typ)), typ)

    def op_rem(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        return self.set(o[0], 'irem<%s>(%s, %s)' % (typ, self.isrc(o[1], typ), self.isrc(o[2], typ)), typ)

    def un_f(self, opc, m, o, fmt32, fmt64=None, drop=()):
        typ = m.pop()
        ftz = self.take(m, 'ftz')
        sat = self.take(m, 'sat')
        for x in drop:
            self.take(m, x)
        self.done(opc, m)
        if typ == 'f64' and not fmt64 or typ not in FLOATT:
            raise Unsupported(opc)
        z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
        e = z((fmt32 if typ == 'f32' else fmt64) % z(self.fsrc(o[1], typ)))
        if sat:
            e = ('satf(%s)' if typ == 'f32' else 'satd(%s)') % e
        return self.set(o[0], e, typ)

    def op_abs(self, opc, m, o):
        if m[-1] in FLOATT:
            return self.un_f(opc, m, o, '__builtin_fabsf(%s)', '__builtin_fabs(%s)')
        typ = m.pop()
        self.done(opc, m)
        x = self.isrc(o[1], typ)
        return self.set(o[0], '(%s < 0 ? 0 - (u64)%s : (u64)%s)' % (x, x, x), typ)

    def op_neg(self, opc, m, o):
        if m[-1] in FLOATT:
            return self.un_f(opc, m, o, '-(%s)', '-(%s)')
        typ = m.pop()
        self.done(opc, m)
        if typ in ('bf16x2', 'f16x2'):
            return self.set(o[0], '(%s) ^ NEG2' % self.isrc(o[1], 'b32'), 'b32')
        return self.set(o[0], '0 - (u64)%s' % self.isrc(o[1], typ), typ)

    def op_rcp(self, opc, m, o):
        if 'approx' in m and m[-1] == 'f64':
            return self.un_f(opc, m, o, '', 'rcp_approx_d(%s)', drop=('approx', 'ftz'))
        return self.un_f(opc, m, o, 'rcpf(%s)', '(1.0 / %s)', drop=('approx', 'rn'))

    def op_sqrt(self, opc, m, o):
        return self.un_f(opc, m, o, '__builtin_sqrtf(%s)', '__builtin_sqrt(%s)', drop=('approx', 'rn'))

    def op_rsqrt(self, opc, m, o):
        if 'approx' in m and m[-1] == 'f64':
            return self.un_f(opc, m, o, '', 'rsqrt_approx_d(%s)', drop=('approx', 'ftz'))
        return self.un_f(opc, m, o, '(1.0f / __builtin_sqrtf(%s))', '(1.0 / __builtin_sqrt(%s))', drop=('approx',))

    def op_ex2(self, opc, m, o):
        return self.un_f(opc, m, o, 'emu_exp2f(%s)', drop=('approx',))

    def op_lg2(self, opc, m, o):
        return self.un_f(opc, m, o, 'emu_log2f(%s)', drop=('approx',))

    def op_tanh(self, opc, m, o):
        return self.un_f(opc, m, o, 'emu_tanhf(%s)', drop=('approx',))

    def op_sin(self, opc, m, o):
        return self.un_f(opc, m, o, 'emu_sinf(%s)', drop=('approx',))

    def op_cos(self, opc, m, o):
        return self.un_f(opc, m, o, 'emu_cosf(%s)', drop=('approx',))

    def op_copysign(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        f = '__builtin_copysign' + ('f' if typ == 'f32' else '')
        return self.set(o[0], '%s(%s, %s)' % (f, self.fsrc(o[2], typ), self.fsrc(o[1], typ)), typ)

    def op_testp(self, opc, m, o):
        typ = m.pop()
        k = m.pop()
        self.done(opc, m)
        x = self.fsrc(o[1], typ)
        e = {'finite': '__builtin_isfinite(%s)', 'infinite': '__builtin_isinf(%s) != 0', 'number': '!__builtin_isnan(%s)',
             'notanumber': '__builtin_isnan(%s)', 'normal': '__builtin_isnormal(%s)'}[k] % x
        return self.setp_(o[0], e)

    def minmax(self, opc, m, o, mx):
        typ = m.pop()
        ftz = self.take(m, 'ftz')
        if typ in FLOATT:
            nan = self.take(m, 'NaN')
            self.done(opc, m)
            if nan:
                raise Unsupported(opc)
            z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
            f = '__builtin_f%s%s' % ('max' if mx else 'min', 'f' if typ == 'f32' else '')
            return self.set(o[0], '%s(%s, %s)' % (f, z(self.fsrc(o[1], typ)), z(self.fsrc(o[2], typ))), typ)
        relu = self.take(m, 'relu')
        self.done(opc, m)
        if relu or typ not in TSIZE:
            raise Unsupported(opc)
        a, b = self.isrc(o[1], typ), self.isrc(o[2], typ)
        ct = '%s%d' % ('s' if typ[0] == 's' else 'u', TSIZE[typ] * 8)
        return self.set(o[0], '((%s)%s %s (%s)%s ? (%s)%s : (%s)%s)' % (ct, a, '>' if mx else '<', ct, b, ct, a, ct, b), typ)

    def op_min(self, opc, m, o):
        return self.minmax(opc, m, o, False)

    def op_max(self, opc, m, o):
        return self.minmax(opc, m, o, True)

    def logic(self, opc, m, o, c):
        typ = m.pop()
        self.done(opc, m)
        if typ == 'pred':
            return self.setp_(o[0], '(bool)(%s %s %s)' % (self.psrc(o[1]), c, self.psrc(o[2])))
        return self.set(o[0], '%s %s %s' % (self.isrc(o[1], typ), c, self.isrc(o[2], typ)), typ)

    def op_and(self, opc, m, o):
        return self.logic(opc, m, o, '&')

    def op_or(self, opc, m, o):
        return self.logic(opc, m, o, '|')

    def op_xor(self, opc, m, o):
        return self.logic(opc, m, o, '^')

    def op_not(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        if typ == 'pred':
            return self.setp_(o[0], '!(%s)' % self.psrc(o[1]))
        return self.set(o[0], '~(%s)' % self.isrc(o[1], typ), typ)

    def op_cnot(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        return self.set(o[0], '(%s == 0)' % self.isrc(o[1], typ), typ)

    def op_lop3(self, opc, m, o):
        if m != ['b32']:
            raise Unsupported(opc)
        return self.set(o[0], 'lop3(%s, %s, %s, %s)' % (*[self.isrc(x, 'b32') for x in o[1:4]], self.isrc(o[4], 'u32')), 'b32')

    def op_shl(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        n = TSIZE[typ] * 8
        return self.set(o[0], 'shl%d(%s, %s)' % (n, self.isrc(o[1], 'u%d' % n), self.isrc(o[2], 'u32')), typ)

    def op_shr(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        n = TSIZE[typ] * 8
        k = 's' if typ[0] == 's' else 'u'
        return self.set(o[0], 'shr%s%d(%s, %s)' % (k, n, self.isrc(o[1], '%s%d' % (k, n)), self.isrc(o[2], 'u32')), typ)

    def op_shf(self, opc, m, o):
        d = self.take(m, 'l', 'r')
        k = self.take(m, 'wrap', 'clamp')
        if m != ['b32'] or not d or not k:
            raise Unsupported(opc)
        c = self.isrc(o[3], 'u32')
        c = '(%s) & 31' % c if k == 'wrap' else 'min_u32(%s, 32)' % c
        if k == 'clamp':
            c = '((%s) > 32 ? 32u : (%s))' % (self.isrc(o[3], 'u32'), self.isrc(o[3], 'u32'))
        return self.set(o[0], 'shf_%s(%s, %s, %s)' % (d, self.isrc(o[1], 'b32'), self.isrc(o[2], 'b32'), c), 'b32')

    def simple(self, opc, m, o, table):
        k = '.'.join(m)
        if k not in table:
            raise Unsupported(opc)
        fn, st, dt = table[k]
        return self.set(o[0], fn % self.isrc(o[1], st), dt)

    def op_brev(self, opc, m, o):
        return self.simple(opc, m, o, {'b32': ('brev32(%s)', 'b32', 'b32'), 'b64': ('brev64(%s)', 'b64', 'b64')})

    def op_popc(self, opc, m, o):
        return self.simple(opc, m, o, {'b32': ('__builtin_popcount(%s)', 'b32', 'u32'), 'b64': ('__builtin_popcountll(%s)', 'b64', 'u32')})

    def op_clz(self, opc, m, o):
        return self.simple(opc, m, o, {'b32': ('clz32(%s)', 'b32', 'u32'), 'b64': ('clz64(%s)', 'b64', 'u32')})

    def op_bfind(self, opc, m, o):
        return self.simple(opc, m, o, {
            'u32': ('bfind_u32(%s)', 'u32', 'u32'), 'u64': ('bfind_u64(%s)', 'u64', 'u32'),
            's32': ('bfind_u32(EMU_INVNEG32(%s))', 'u32', 'u32'), 's64': ('bfind_u64(EMU_INVNEG64(%s))', 'u64', 'u32'),
            'shiftamt.u32': ('bfind_sa_u32(%s)', 'u32', 'u32'), 'shiftamt.u64': ('bfind_sa_u64(%s)', 'u64', 'u32')})

    def op_fns(self, opc, m, o):
        if m != ['b32']:
            raise Unsupported(opc)
        return self.set(o[0], 'fns32(%s, %s, %s)' % (self.isrc(o[1], 'b32'), self.isrc(o[2], 'b32'), self.isrc(o[3], 's32')), 'b32')

    def op_bfe(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        if typ not in ('u32', 's32', 'u64'):
            raise Unsupported(opc)
        return self.set(o[0], 'bfe_%s(%s, %s, %s)' % (typ, self.isrc(o[1], typ), self.isrc(o[2], 'u32'), self.isrc(o[3], 'u32')), typ)

    def op_bfi(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        return self.set(o[0], 'bfi%s(%s, %s, %s, %s)' % (typ[1:], self.isrc(o[1], typ), self.isrc(o[2], typ),
                                                        self.isrc(o[3], 'u32'), self.isrc(o[4], 'u32')), typ)

    def op_sad(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        return self.set(o[0], 'sad<%s>(%s, %s, %s)' % (typ, *[self.isrc(x, typ) for x in o[1:4]]), typ)

    def op_bmsk(self, opc, m, o):
        k = self.take(m, 'wrap', 'clamp')
        if m != ['b32'] or not k:
            raise Unsupported(opc)
        return self.set(o[0], 'bmsk(%s, %s, %d)' % (self.isrc(o[1], 'u32'), self.isrc(o[2], 'u32'), k == 'clamp'), 'b32')

    def op_szext(self, opc, m, o):
        k = self.take(m, 'wrap', 'clamp')
        if m not in (['u32'], ['s32']) or not k:
            raise Unsupported(opc)
        return self.set(o[0], 'szext(%s, %s, %d, %d)' % (self.isrc(o[1], 'u32'), self.isrc(o[2], 'u32'), k == 'clamp', m[0] == 's32'), 'b32')

    def op_mul24(self, opc, m, o):
        if m not in (['lo', 'u32'], ['lo', 's32']):
            raise Unsupported(opc)
        f = '((s32)((%s) << 8) >> 8)' if m[1] == 's32' else '((%s) & 0xffffffu)'
        return self.set(o[0], '(u32)%s * (u32)%s' % (f % self.isrc(o[1], 'u32'), f % self.isrc(o[2], 'u32')), 'b32')

    def op_prmt(self, opc, m, o):
        if m != ['b32']:
            raise Unsupported(opc)
        return self.set(o[0], 'prmt(%s, %s, %s)' % tuple(self.isrc(x, 'b32') for x in o[1:4]), 'b32')

    def op_dp4a(self, opc, m, o):
        if len(m) != 2 or m[0] not in ('s32', 'u32') or m[1] not in ('s32', 'u32'):
            raise Unsupported(opc)
        t8 = {'s32': 's8', 'u32': 'u8'}
        return self.set(o[0], 'dp4a<%s, %s>(%s, %s, %s)' % (t8[m[0]], t8[m[1]], *[self.isrc(x, 'b32') for x in o[1:4]]), 'b32')

    def cmp(self, opc, c, typ, ftz, a, b):
        if typ in FLOATT:
            z = (lambda e: 'Z(%s)' % e) if (ftz and typ == 'f32') else (lambda e: e)
            x, y = z(self.fsrc(a, typ)), z(self.fsrc(b, typ))
            C = {'eq': '==', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>='}
            if c in C:
                return '(%s %s %s)' % (x, C[c], y)
            if c == 'ne':
                return '(%s < %s || %s > %s)' % (x, y, x, y)
            U = {'equ': '!(%s < %s || %s > %s)' % (x, y, x, y), 'neu': '!(%s == %s)' % (x, y), 'ltu': '!(%s >= %s)' % (x, y),
                 'leu': '!(%s > %s)' % (x, y), 'gtu': '!(%s <= %s)' % (x, y), 'geu': '!(%s < %s)' % (x, y),
                 'num': '!__builtin_isunordered(%s, %s)' % (x, y), 'nan': '(bool)__builtin_isunordered(%s, %s)' % (x, y)}
            if c in U:
                return '(%s)' % U[c]
            raise Unsupported(opc)
        n = TSIZE[typ] * 8
        k = 's' if typ[0] == 's' else 'u'
        C = {'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'lo': '<', 'ls': '<=', 'hi': '>', 'hs': '>='}
        if c not in C:
            raise Unsupported(opc)
        if c in ('lo', 'ls', 'hi', 'hs'):
            k = 'u'
        ct = '%s%d' % (k, n)
        return '((%s)%s %s (%s)%s)' % (ct, self.isrc(a, ct), C[c], ct, self.isrc(b, ct))

    def op_setp(self, opc, m, o):
        typ = m.pop()
        ftz = self.take(m, 'ftz')
        c = m.pop(0)
        bop = self.take(m, 'and', 'or', 'xor')
        self.done(opc, m)
        e = self.cmp(opc, c, typ, ftz, o[1], o[2])
        dst = o[0].split('|')
        if not bop:
            if len(dst) == 1:
                return self.setp_(dst[0], e)
            return '{ bool c_ = %s; %s %s }' % (e, self.setp_(dst[0], 'c_'), self.setp_(dst[1], '!c_'))
        q = self.psrc(o[3])
        s = {'and': '&&', 'or': '||', 'xor': '!='}[bop]
        r = '{ bool c_ = %s, q_ = %s; %s' % (e, q, self.setp_(dst[0], '(c_ %s q_)' % s))
        if len(dst) > 1:
            r += ' ' + self.setp_(dst[1], '(!c_ %s q_)' % s)
        return r + ' }'

    def op_selp(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        p = self.psrc(o[3])
        rd = self.reg(o[0])
        if rd and rd[2] and TSIZE[typ] * 8 == rd[1]:
            ft = 'f32' if rd[1] == 32 else 'f64'
            return self.set(o[0], '(%s ? %s : %s)' % (p, self.fany(o[1], ft), self.fany(o[2], ft)), ft)
        bt = 'b%d' % (TSIZE[typ] * 8)
        return self.set(o[0], '(%s ? %s : %s)' % (p, self.isrc(o[1], bt), self.isrc(o[2], bt)), bt)

    def fany(self, op, ft):
        """operand bits viewed as a float of type ft (no numeric conversion)"""
        r = self.reg(op.strip())
        if r and r[2]:
            return r[0]
        n = 32 if ft == 'f32' else 64
        return ('F((u32)(%s))' if n == 32 else 'D((u64)(%s))') % self.raw(op)[0]

    def op_mov(self, opc, m, o):
        typ = m.pop()
        self.done(opc, m)
        if typ == 'pred':
            return self.setp_(o[0], self.psrc(o[1]))
        d, s = o[0].strip(), o[1].strip()
        n = TSIZE[typ] * 8
        if d.startswith('{') and s.startswith('{'):
            raise Unsupported(opc)
        if d.startswith('{'):
            ds = self.vec(d)
            w = n // len(ds)
            r = '{ u%d v_ = %s; ' % (n, self.isrc(s, 'b%d' % n))
            for i, x in enumerate(ds):
                r += self.set(x, '(u%d)(v_ >> %d)' % (w, i * w), 'b%d' % w) + ' '
            return r + '}'
        if s.startswith('{'):
            ss = self.vec(s)
            w = n // len(ss)
            e = ' | '.join('((u%d)(u%d)%s << %d)' % (n, w, self.isrc(x, 'b%d' % w), i * w) for i, x in enumerate(ss))
            return self.set(d, e, 'b%d' % n)
        rd = self.reg(d)
        if rd and rd[2] and rd[1] == n:
            ft = 'f32' if n == 32 else 'f64'
            return self.set(d, self.fany(s, ft), ft)
        return self.set(d, self.isrc(s, 'b%d' % n), 'b%d' % n)

    # ---- conversions -------------------------------------------------------------------------------------------
    MINI = {'e4m3x2': ('e4m3', 8), 'e5m2x2': ('e5m2', 8), 'e2m1x2': ('e2m1', 4)}

    def op_cvt(self, opc, m, o):
        rnd = self.take(m, 'rn', 'rz', 'rm', 'rp', 'rna', 'rni', 'rzi', 'rmi', 'rpi')
        ftz = self.take(m, 'ftz')
        sat = self.take(m, 'sat')
        satf = self.take(m, 'satfinite')
        if len(m) != 2:
            raise Unsupported(opc)
        dt, st = m
        z = (lambda e: 'Z(%s)' % e) if ftz else (lambda e: e)
        ints = lambda t: t[0] in 'us' and t[1:] in ('8', '16', '32', '64')
        if ints(dt) and ints(st):
            if rnd or ftz or satf:
                raise Unsupported(opc)
            x = self.isrc(o[1], st)
            if sat:
                if TSIZE[st] == 8:
                    raise Unsupported(opc)
                x = 'clampi<%s, s64>((s64)(%s)%s)' % (dt, st, x)
            else:
                x = '(%s)(%s)(%s)' % (dt, st, x)
            return self.set(o[0], x, dt)
        if ints(dt) and st in FLOATT:
            if rnd not in ('rni', 'rzi', 'rmi', 'rpi') or satf:
                raise Unsupported(opc)
            x = self.fsrc(o[1], st)
            if st == 'f32':
                x = z(x)
            p = 'f2i' if st == 'f32' else 'd2i'
            if TSIZE[dt] >= 4:
                e = '%s_%s_%s(%s)' % (p, rnd, dt, x)
            elif st == 'f32':
                e = 'clampi<%s, s32>(f2i_%s_s32(%s))' % (dt, rnd, x)
            else:
                e = 'd2i_small<%s>(%s, d2i_%s_s32(%s))' % (dt, x, rnd, x)
            return self.set(o[0], e, dt)
        if dt in FLOATT and ints(st):
            if rnd not in (None, 'rn') or satf or sat:
                raise Unsupported(opc)
            return self.set(o[0], '(%s)(%s)%s' % (dt, st, self.isrc(o[1], st)), dt)
        if dt in FLOATT and st in FLOATT:
            x = self.fsrc(o[1], st)
            if st == 'f32':
                x = z(x)
            if dt == st:
                if rnd in ('rni', 'rzi', 'rmi', 'rpi'):
                    x = 'frint_%s(%s)' % (rnd, x)
                elif rnd:
                    raise Unsupported(opc)
            elif dt == 'f64':
                x = '(f64)%s' % x
            else:
                if rnd != 'rn':
                    raise Unsupported(opc)
                x = '(f32)%s' % x
            if dt == 'f32':
                x = z(x)
            if sat:
                x = ('satf(%s)' if dt == 'f32' else 'satd(%s)') % x
            return self.set(o[0], x, dt)
        if sat or ftz:
            raise Unsupported(opc)
        half = {'f16': 'h', 'bf16': 'b'}
        if dt == 'f32' and st in half and not rnd:
            return self.set(o[0], '%s2f(%s)' % (half[st], self.isrc(o[1], 'b16')), 'f32')
        if dt in half and st == 'f32' and rnd in ('rn', 'rz'):
            f = 'f2%s%s' % (half[dt], '' if rnd == 'rn' else '_rz')
            e = '%s(%s)' % (f, self.fsrc(o[1], 'f32'))
            if satf:
                e = 'satfin_%s(%s)' % (half[dt], e)
            return self.set(o[0], e, 'b16')
        if dt in ('f16x2', 'bf16x2') and st == 'f32' and rnd in ('rn', 'rz'):
            h = half[dt[:-2]]
            f = 'f2%s%s' % (h, '' if rnd == 'rn' else '_rz')
            g = 'satfin_%s(%s(%%s))' % (h, f) if satf else f + '(%s)'
            return self.set(o[0], 'pk(%s, %s)' % (g % self.fsrc(o[1], 'f32'), g % self.fsrc(o[2], 'f32')), 'b32')
        if dt == 'tf32' and st == 'f32' and rnd == 'rna' and not satf:
            return self.set(o[0], 'f2tf32_rna(%s)' % self.fsrc(o[1], 'f32'), 'b32')
        if dt in ('f16x2', 'bf16x2') and st in self.MINI and rnd == 'rn' and not satf:
            nm, bits = self.MINI[st]
            x = self.isrc(o[1], 'b16' if bits == 8 else 'b8')
            hi = '%s_f((u8)((%s) >> %d))' % (nm, x, bits)
            lo = '%s_f((u8)((%s) & %d))' % (nm, x, (1 << bits) - 1)
            f = 'f2' + half[dt[:-2]]
            return self.set(o[0], 'pk(%s(%s), %s(%s))' % (f, hi, f, lo), 'b32')
        if dt in self.MINI and st == 'f32' and rnd in ('rn', 'rz') and satf:
            nm, bits = self.MINI[dt]
            r = '%d' % (rnd == 'rz')
            e = '((u32)f2%s(%s, %s) << %d | f2%s(%s, %s))' % (nm, self.fsrc(o[1], 'f32'), r, bits, nm, self.fsrc(o[2], 'f32'), r)
            return self.set(o[0], e, 'b16' if bits == 8 else 'b8')
        if dt in self.MINI and st in ('f16x2', 'bf16x2') and rnd in ('rn', 'rz') and satf:
            nm, bits = self.MINI[dt]
            g = half[st[:-2]] + '2f'
            x = self.isrc(o[1], 'b32')
            r = '%d' % (rnd == 'rz')
            e = '((u32)f2%s(%s((u16)(%s >> 16)), %s) << %d | f2%s(%s((u16)%s), %s))' % (nm, g, x, r, bits, nm, g, x, r)
            return self.set(o[0], e, 'b16' if bits == 8 else 'b8')
        raise Unsupported(opc)

    def op_cvta(self, opc, m, o):
        typ = m.pop()
        to = self.take(m, 'to')
        sp = m.pop()
        self.done(opc, m)
        if sp in ('global', 'const', 'local', 'param'):
            return self.set(o[0], self.isrc(o[1], 'b64'), 'b64')
        if sp != 'shared':
            raise Unsupported(opc)
        if to:
            e = '(u32)(%s - (u64)t->sm)' % self.isrc(o[1], 'b64')
            return self.set(o[0], e, 'b%d' % (8 * TSIZE[typ]))
        return self.set(o[0], '(u64)t->sm + (u32)%s' % self.isrc(o[1], 'b32'), 'b64')

    def op_isspacep(self, opc, m, o):
        sp = m.pop()
        self.done(opc, m)
        a = self.isrc(o[1], 'b64')
        e = {'shared': 'in_shared(t, %s)', 'local': 'in_stack(t, %s)', 'global': '(!in_shared(t, %s) && !in_stack(t, ' + a + '))'}[sp] % a
        return self.setp_(o[0], e)

    # ---- memory --------------------------------------------------------------------------------------------------
    def memq(self, opc, m):
        q = {}
        q['typ'] = m.pop()
        q['vec'] = int((self.take(m, 'v2', 'v4', 'v8') or 'v1')[1:])
        q['space'] = 'generic'
        for s in ('global', 'shared', 'shared::cta', 'local', 'param', 'const'):
            if s in m:
                m.remove(s)
                q['space'] = s.split('::')[0]
                break
        q['cache'] = self.take(m, *CACHE)
        q['nc2'] = self.take(m, 'nc')
        q['volatile'] = self.take(m, 'volatile')
        q['order'] = self.take(m, 'acquire', 'release', 'relaxed')
        q['scope'] = self.take(m, 'gpu', 'sys', 'cta', 'cluster')
        self.take(m, 'unified')
        self.take(m, 'uni')
        self.done(opc, m)
        if q['typ'] not in TSIZE:
            raise Unsupported(opc)
        return q

    def op_ld(self, opc, m, o):
        q = self.memq(opc, m)
        typ, nv, sp = q['typ'], q['vec'], q['space']
        n = TSIZE[typ]
        dst = self.vec(o[0])
        if len(dst) != nv:
            raise Unsupported('vector width ' + opc)
        if sp == 'param' and o[1].strip().startswith('[%'):
            a = self.addr(o[1], 'param')
            return '{ const u8* p_ = (const u8*)(%s); ' % a + ' '.join(
                self.set(d, 'ldp<u%d>(p_, %d)' % (8 * n, i * n), self.ity(typ)) for i, d in enumerate(dst)) + ' }'
        if sp == 'param':
            a = o[1].strip()[1:-1]
            mm = re.match(r'^([\w$.]+)(?:\s*\+\s*(-?\d+))?$', a)
            off = int(mm[2]) if mm[2] else 0
            if mm[1] in self.params:
                b = self.params[mm[1]] + off
                return ' '.join(self.set(d, 'ldp<u%d>(P, %d)' % (8 * n, b + i * n), self.ity(typ)) for i, d in enumerate(dst))
            if mm[1] in self.call_params:
                return ' '.join(self.set(d, 'ldp<u%d>(%s, %d)' % (8 * n, cname(mm[1]), off + i * n), self.ity(typ)) for i, d in enumerate(dst))
            raise Unsupported('ld.param from unknown symbol ' + a)
        a = self.addr(o[1], 'shared' if sp == 'shared' else sp)
        poll = q['volatile'] or q['cache'] == 'cv' or q['order'] == 'acquire' or q['order'] == 'relaxed'
        if sp == 'global' and (q['volatile'] or q['order']):
            self.coop = True
        fn = {'global': 'ldg', 'const': 'ldg', 'shared': 'lds', 'generic': 'ldx', 'local': 'ldl'}[sp]
        tail = ''
        if poll:
            if sp == 'generic':
                raise Unsupported('polling load through a generic address: ' + opc)
            if sp in ('global', 'const'):
                fn, tail = 'ldg_poll', ', %d' % (1 if q['order'] == 'acquire' else 2 if q['cache'] == 'cv' and not q['volatile'] and not q['order'] else 0)
            elif sp == 'shared':
                fn = 'lds_poll'
        tot = n * nv
        if nv == 1:
            return self.set(dst[0], '%s<u%d>(t, %s, %d%s)' % (fn, 8 * n, a, self.pc, tail), self.ity(typ))
        T = 'u%d' % (8 * tot) if tot <= 8 else 'Blk<%d>' % tot
        s = '{ %s v_ = %s<%s>(t, %s, %d%s); ' % (T, fn, T, a, self.pc, tail)
        for i, d in enumerate(dst):
            if d == '_':
                continue
            if tot <= 8:
                s += self.set(d, '(u%d)(v_ >> %d)' % (8 * n, 8 * n * i), self.ity(typ)) + ' '
            else:
                s += self.set(d, 'ldp<u%d>(v_.b, %d)' % (8 * n, n * i), self.ity(typ)) + ' '
        return s + '}'

    @staticmethod
    def ity(typ):
        return {'f16': 'b16', 'bf16': 'b16', 'f32': 'b32', 'f64': 'b64'}.get(typ, typ)

    def op_ldu(self, opc, m, o):
        return self.op_ld(opc, m, o)

    def op_st(self, opc, m, o):
        q = self.memq(opc, m)
        typ, nv, sp = q['typ'], q['vec'], q['space']
        n = TSIZE[typ]
        src = self.vec(o[1])
        if len(src) != nv:
            raise Unsupported('vector width ' + opc)
        bt = 'b%d' % (8 * n)
        if sp == 'param':
            a = o[0].strip()[1:-1]
            mm = re.match(r'^([\w$.]+)(?:\s*\+\s*(-?\d+))?$', a)
            off = int(mm[2]) if mm[2] else 0
            if mm[1] not in self.call_params:
                raise Unsupported('st.param to unknown symbol ' + a)
            return ' '.join('{ u%d v_ = (u%d)%s; memcpy(%s + %d, &v_, %d); }' % (8 * n, 8 * n, self.isrc(x, bt), cname(mm[1]), off + i * n, n)
                            for i, x in enumerate(src))
        a = self.addr(o[0], 'shared' if sp == 'shared' else sp)
        fn = {'global': 'stg', 'shared': 'sts', 'generic': 'stx', 'local': 'stl'}[sp]
        if q['order'] in ('release', 'relaxed') or q['volatile']:
            if sp == 'global':
                self.coop = True
                fn = 'stg_rel' if q['order'] == 'release' else 'stg_rlx'
            elif sp != 'shared':
                raise Unsupported(opc)
        tot = n * nv
        if nv == 1:
            return '%s<u%d>(t, %s, (u%d)%s, %d);' % (fn, 8 * n, a, 8 * n, self.isrc(src[0], bt), self.pc)
        if fn in ('stg_rel', 'stg_rlx') and tot > 8:
            raise Unsupported(opc)
        if tot <= 8:
            e = ' | '.join('((u%d)(u%d)%s << %d)' % (8 * tot, 8 * n, self.isrc(x, bt), 8 * n * i) for i, x in enumerate(src))
            return '%s<u%d>(t, %s, (u%d)(%s), %d);' % (fn, 8 * tot, a, 8 * tot, e, self.pc)
        s = '{ Blk<%d> v_; ' % tot
        s += 'u%d w_[%d] = {%s}; memcpy(&v_, w_, %d); ' % (8 * n, nv, ', '.join('(u%d)%s' % (8 * n, self.isrc(x, bt)) for x in src), tot)
        return s + '%s<Blk<%d>>(t, %s, v_, %d); }' % (fn, tot, a, self.pc)

    ATOM = {'add': 'A_ADD', 'and': 'A_AND', 'or': 'A_OR', 'xor': 'A_XOR', 'min': 'A_MIN', 'max': 'A_MAX', 'exch': 'A_EXCH',
            'inc': 'A_INC', 'dec': 'A_DEC', 'cas': 'A_CAS'}

    @staticmethod
    def slot_atoms(stmts):
        """Numbers of the global atomics whose result becomes part of an address (the thread has taken a slot in a list). The other ones
        that somebody looks at count arrivals: whoever comes last goes on, so they need a fence in front of them like a flag does."""
        names = re.compile(r'%[\w$]+')
        flow, addr, todo = {}, set(), []
        for i, (_, _, opc, ops) in enumerate(stmts):
            q = opc.split('.')
            if q[0] in ('ld', 'st', 'atom', 'red', 'cp', 'prefetch'):
                for o in ops:
                    if o.startswith('['):
                        addr.update(names.findall(o))
                if q[0] == 'atom' and 'global' in q:
                    todo.append((i, names.findall(ops[0])))
            elif len(ops) > 1 and q[0] not in ('setp', 'call', 'bar', 'mma'):
                dst = names.findall(ops[0])
                for o in ops[1:]:
                    for x in names.findall(o):
                        flow.setdefault(x, set()).update(dst)
        out = set()
        for i, start in todo:
            seen, work = set(start), list(start)
            while work:
                for y in flow.get(work.pop(), ()):
                    if y not in seen:
                        seen.add(y)
                        work.append(y)
            if not start or seen & addr:
                out.add(i)
        return out

    def op_atom(self, opc, m, o, red=False):
        typ = m.pop()
        k = m.pop()
        self.take(m, 'acquire', 'release', 'relaxed', 'acq_rel')
        self.take(m, 'gpu', 'sys', 'cta', 'cluster')
        sp = self.take(m, 'global', 'shared', 'shared::cta') or 'generic'
        sp = sp.split('::')[0]
        self.done(opc, m)
        if k not in self.ATOM or typ not in TSIZE or TSIZE[typ] < 4:
            raise Unsupported(opc)
        A = self.ATOM[k]
        n = TSIZE[typ] * 8
        ct = 'u%d' % n
        if typ in FLOATT:
            if k not in ('add', 'min', 'max') or (n == 64 and k != 'add'):
                raise Unsupported(opc)
            A = {'add': 'A_FADD', 'min': 'A_FMIN', 'max': 'A_FMAX'}[k]
        elif k in ('min', 'max') and typ[0] == 's':
            ct = 's%d' % n
        if red:
            o = ['_'] + o
        a = self.addr(o[1], sp)
        b = self.isrc(o[2], 'b%d' % n)
        c = self.isrc(o[3], 'b%d' % n) if k == 'cas' else '0'
        fn = {'global': 'atomg', 'shared': 'atoms', 'generic': 'atomx'}[sp]
        poll = ', %s, %s' % ('true' if k in ('cas', 'exch') and not red else 'false', 'false' if red or self.pc in self.slots else 'true') if sp == 'global' else ''
        return self.set(o[0], '%s<%s, %s>(t, %s, (%s)%s, (%s)%s, %d%s)' % (fn, A, ct, a, ct, b, ct, c, self.pc, poll), 'b%d' % n)

    def op_red(self, opc, m, o):
        return self.op_atom(opc, m, o, red=True)

    def op_prefetch(self, opc, m, o):
        return ';'

    def op_createpolicy(self, opc, m, o):
        return self.set(o[0], '0', 'b64')

    def op_griddepcontrol(self, opc, m, o):
        # The emulator serializes the producer and consumer grids in stream
        # order. This executes the arithmetic, without modeling any overlap.
        if m in (['wait'], ['launch_dependents']) and not o:
            return ';'
        raise Unsupported(opc)

    def op_membar(self, opc, m, o):
        return 'emu_fence(t);'

    def op_fence(self, opc, m, o):
        return 'emu_fence(t);'

    # ---- control ---------------------------------------------------------------------------------------------------
    def op_bra(self, opc, m, o):
        self.take(m, 'uni')
        self.done(opc, m)
        lab = cname(o[0])
        if o[0] in self.labels_seen:
            return '{ emu_backedge(t); goto %s; }' % lab
        return 'goto %s;' % lab

    def op_brx(self, opc, m, o):
        self.take(m, 'uni')
        if m != ['idx']:
            raise Unsupported(opc)
        tab = self.branch_tables.get(o[1])
        if not tab:
            raise Unsupported('branch table ' + o[1])
        s = '{ emu_backedge(t); switch (%s) { ' % self.isrc(o[0], 'u32')
        s += ' '.join('case %d: goto %s;' % (i, cname(x)) for i, x in enumerate(tab))
        return s + ' default: emu_unsupported(t, "brx.idx index out of range", %d); } }' % self.pc

    def op_ret(self, opc, m, o):
        self.take(m, 'uni')
        self.done(opc, m)
        return 'return;'

    op_exit = op_ret

    def op_trap(self, opc, m, o):
        return 'emu_unsupported(t, "trap", %d);' % self.pc

    def op_nanosleep(self, opc, m, o):
        return 'emu_spin(t);'

    def op_bar(self, opc, m, o):
        k = '.'.join(m)
        if k == 'warp.sync':
            return 'emu_warp_sync(t, %d, %s, emu_op_nop, 0, 0);' % (self.pc, self.isrc(o[0], 'b32'))
        if k in ('sync', 'cta.sync') and len(o) == 1:
            return 'emu_bar(t, %s, %d);' % (self.isrc(o[0], 'u32'), self.pc)
        raise Unsupported(opc + ' ' + ', '.join(o))

    def op_barrier(self, opc, m, o):
        self.take(m, 'cta')
        k = '.'.join(m)
        if k in ('sync', 'sync.aligned') and len(o) == 1:
            return 'emu_bar(t, %s, %d);' % (self.isrc(o[0], 'u32'), self.pc)
        raise Unsupported(opc)

    # ---- warp-level ---------------------------------------------------------------------------------------------------
    def op_shfl(self, opc, m, o):
        if len(m) != 3 or m[0] != 'sync' or m[2] != 'b32' or len(o) != 5:
            raise Unsupported(opc)
        mode = {'up': 0, 'down': 1, 'bfly': 2, 'idx': 3}[m[1]]
        d = o[0].split('|')
        s = '{ SlotShfl s_ = {%s, %s, %s, 0, 0}; emu_warp_sync(t, %d, %s, emu_op_shfl, &s_, (const void*)%dl); ' % (
            self.isrc(o[1], 'b32'), self.isrc(o[2], 'u32'), self.isrc(o[3], 'u32'), self.pc, self.isrc(o[4], 'b32'), mode)
        s += self.set(d[0], 's_.d', 'b32')
        if len(d) > 1:
            s += ' ' + self.setp_(d[1], 's_.p')
        return s + ' }'

    def op_vote(self, opc, m, o):
        if m[0] != 'sync':
            raise Unsupported(opc)
        k = '.'.join(m[1:])
        aux = {'ballot.b32': 0, 'any.pred': 1, 'all.pred': 2, 'uni.pred': 3}.get(k)
        if aux is None:
            raise Unsupported(opc)
        s = '{ SlotVote s_ = {(u32)(%s), 0}; emu_warp_sync(t, %d, %s, emu_op_vote, &s_, (const void*)%dl); ' % (
            self.psrc(o[1]), self.pc, self.isrc(o[2], 'b32'), aux)
        return s + (self.set(o[0], 's_.d', 'b32') if aux == 0 else self.setp_(o[0], '(bool)s_.d')) + ' }'

    def op_match(self, opc, m, o):
        k = '.'.join(m)
        mm = re.match(r'^(any|all)\.sync\.b(32|64)$', k)
        if not mm:
            raise Unsupported(opc)
        d = o[0].split('|')
        s = '{ SlotMatch s_ = {(u64)%s, 0, 0}; emu_warp_sync(t, %d, %s, emu_op_match, &s_, (const void*)%dl); ' % (
            self.isrc(o[1], 'b' + mm[2]), self.pc, self.isrc(o[2], 'b32'), mm[1] == 'all')
        s += self.set(d[0], 's_.d', 'b32')
        if len(d) > 1:
            s += ' ' + self.setp_(d[1], '(bool)s_.p')
        return s + ' }'

    def op_ldmatrix(self, opc, m, o):
        k = '.'.join(m)
        mm = re.match(r'^sync\.aligned\.(m8n8|m16n16)\.x([124])(\.trans)?(?:\.(shared|shared::cta))?\.(b16|b8)$', k)
        if not mm or (mm[1] == 'm16n16') != (mm[5] == 'b8') or (mm[1] == 'm16n16' and (not mm[3] or mm[2] == '4')):
            raise Unsupported(opc)
        num, tr, big = int(mm[2]), 1 if mm[3] else 0, 1 if mm[1] == 'm16n16' else 0
        d = self.vec(o[0])
        if len(d) != num * (2 if big else 1):
            raise Unsupported(opc)
        if mm[4]:
            a = '(u64)(%s)' % self.addr(o[1], 'shared')
        else:
            a = '(%s) - (u64)t->sm' % self.addr(o[1], 'generic')
        s = '{ static const AuxLdm x_ = {%d, %d, %d, 0}; SlotLdm s_; s_.addr = %s; emu_warp_sync(t, %d, ~0u, emu_op_ldmatrix, &s_, &x_); ' % (
            num, tr, big, a, self.pc)
        return s + ' '.join(self.set(x, 's_.d[%d]' % i, 'b32') for i, x in enumerate(d)) + ' }'

    MT = {'f16': 'MT_F16', 'bf16': 'MT_BF16', 'tf32': 'MT_TF32', 'e4m3': 'MT_E4M3', 'e5m2': 'MT_E5M2', 'e2m1': 'MT_E2M1P',
          'e3m2': 'MT_E3M2', 'e2m3': 'MT_E2M3'}

    def op_mma(self, opc, m, o):
        k = '.'.join(m)
        mm = re.match(r'^sync\.aligned\.m16n8k(8|16|32)\.row\.col(\.kind::(?:mxf8f6f4|f8f6f4))?(\.block_scale(?:\.scale_vec::1X)?)?'
                      r'(\.satfinite)?\.(f32|s32)\.(\w+)\.(\w+)\.(f32|s32)(\.ue8m0)?$', k)
        if not mm:
            raise Unsupported(opc)
        K, dt, at, bt, ct = int(mm[1]), mm[5], mm[6], mm[7], mm[8]
        scaled = bool(mm[3])
        if scaled != bool(mm[9]) or dt != ct or (scaled and mm[2] != '.kind::mxf8f6f4'):
            raise Unsupported(opc)
        d, a, b, c = [self.vec(x) for x in o[:4]]
        ok = False
        if dt == 's32':
            ok = K == 32 and at in ('s8', 'u8') and bt in ('s8', 'u8') and not mm[2] and (len(a), len(b)) == (4, 2)
        elif at in ('f16', 'bf16'):
            ok = K == 16 and at == bt and not mm[2] and (len(a), len(b)) == (4, 2)
        elif at == 'tf32':
            ok = K == 8 and bt == at and not mm[2] and (len(a), len(b)) == (4, 2)
        elif at in self.MT and bt in self.MT:
            ok = K == 32 and (len(a), len(b)) == (4, 2)
            if at in ('e3m2', 'e2m3', 'e2m1') or bt in ('e3m2', 'e2m3', 'e2m1'):
                ok = ok and bool(mm[2])
        if not ok or len(c) != 4 or len(d) != 4 or len(o) != (8 if scaled else 4):
            raise Unsupported(opc)
        sel = [0, 0, 0, 0]
        sa = sb = '0x7f7f7f7fu'
        if scaled:
            sa, sb = self.isrc(o[4], 'b32'), self.isrc(o[6], 'b32')
            sel = [int(x) for x in self.vec(o[5]) + self.vec(o[7])]
        B = lambda x: self.isrc(x, 'b32')
        if dt == 's32':
            aux = '{%d, 0, 0, 0, 0, 0, 0, 0, %d, %d}' % (K, bool(mm[4]), (at == 'u8') | (bt == 'u8') << 1)
            fn = 'emu_op_mma_s8'
        else:
            aux = '{%d, %s, %s, %d, %d, %d, %d, %d, 0, 0}' % (K, self.MT[at], self.MT[bt], scaled, *sel)
            fn = 'emu_op_mma_fp'
        s = '{ static const AuxMma x_ = %s; SlotMma s_ = {{%s}, {%s}, {%s}, %s, %s, {}}; emu_warp_sync(t, %d, ~0u, %s, &s_, &x_); ' % (
            aux, ', '.join(map(B, a)), ', '.join(map(B, b)), ', '.join(map(B, c)), sa, sb, self.pc, fn)
        return s + ' '.join(self.set(x, 's_.d[%d]' % i, 'b32') for i, x in enumerate(d)) + ' }'

    # ---- cp.async ----------------------------------------------------------------------------------------------------------
    def op_cp(self, opc, m, o):
        if m[0] != 'async':
            raise Unsupported(opc)
        m = m[1:]
        if m == ['commit_group']:
            return 'emu_cp_commit(t);'
        if m == ['wait_all']:
            return 'emu_cp_commit(t); emu_cp_wait(t, 0, %d);' % self.pc
        if m == ['wait_group']:
            return 'emu_cp_wait(t, %s, %d);' % (self.isrc(o[0], 'u32'), self.pc)
        lvl = self.take(m, 'ca', 'cg')
        if not lvl or m[0] not in ('shared', 'shared::cta') or m[1] != 'global':
            raise Unsupported(opc)
        rest = m[2:]
        hint = 'L2::cache_hint' in rest
        for x in rest:
            if x not in ('L2::128B', 'L2::256B', 'L2::cache_hint'):
                raise Unsupported(opc)
        size = int(o[2], 0)
        if (lvl == 'cg' and size != 16) or (lvl == 'ca' and size not in (4, 8, 16)):
            raise Unsupported(opc + ' size')
        ex = o[3:]
        if hint:
            ex = ex[:-1]
        src = '%d' % size
        if len(ex) == 1:
            if ex[0].startswith('%p') or ex[0].startswith('!'):
                src = '(%s ? 0u : %du)' % (self.psrc(ex[0]), size)
            else:
                src = self.isrc(ex[0], 'u32')
        elif ex:
            raise Unsupported(opc + ' operands')
        return 'emu_cp_async(t, %s, %s, %d, %s, %d);' % (self.addr(o[0], 'shared'), self.addr(o[1], 'global'), size, src, self.pc)

    # ---- calls to the few known externals ---------------------------------------------------------------------------------------
    def op_call(self, opc, m, o):
        self.take(m, 'uni')
        self.done(opc, m)
        ret = None
        if o[0].startswith('('):
            ret = split_top(o[0][1:-1])
            o = o[1:]
        fn = o[0]
        args = split_top(o[1][1:-1]) if len(o) > 1 else []
        A = lambda i, t: 'ldp<%s>(%s, 0)' % (t, cname(args[i]))
        if fn == 'cudaGraphSetConditional':
            return 'emu_set_conditional(%s, %s);' % (A(0, 'u64'), A(1, 'u32'))
        if fn == 'vprintf':
            return '{ int r_ = emu_vprintf(t, %s, %s); memcpy(%s, &r_, 4); }' % (A(0, 'u64'), A(1, 'u64'), cname(ret[0]))
        if fn == '__assertfail':
            return 'emu_assertfail(t, %s, %s, %s, %s);' % (A(0, 'u64'), A(1, 'u64'), A(2, 'u32'), A(3, 'u64'))
        raise Unsupported('call to ' + fn)

    # ---- register typing ----------------------------------------------------------------------------------------------------------
    def infer(self, stmts):
        """vote on which 32/64-bit registers hold floats, so that most of the code needs no bit casts"""
        votes = {}
        links = []
        for scopes, pred, opc, ops in stmts:
            self.scopes = scopes
            mods = opc.split('.')
            typ = mods[-1]
            flat = []
            for x in ops:
                flat += self.vec(x) if x.startswith('{') else x.split('|')
            regs = [self.reg(x.strip('!')) for x in flat if x and x[0] not in '[' and not x[0].isdigit()]
            regs = [r for r in regs if r and r[1] in (32, 64)]
            base = mods[0]
            if base in ('mov', 'selp'):
                if len(regs) > 1:
                    links.append(regs)
                continue
            for i, x in enumerate(flat):
                if not x or x[0] == '[' or x[0].isdigit():
                    continue
                r = self.reg(x.strip('!'))
                if not r or r[1] not in (32, 64):
                    continue
                f = 0
                if typ in FLOATT and base not in ('ld', 'st', 'atom', 'red', 'cvt'):
                    f = 1
                elif base == 'cvt':
                    f = 1 if (i == 0 and mods[-2] in FLOATT) or (i > 0 and typ in FLOATT) else -1
                elif base in ('ld', 'st', 'shfl', 'ldmatrix'):
                    f = 0
                elif base == 'mma':
                    f = 0.25 if '.f32.' in opc and (i < 4 or 10 <= i < 14) else -0.25
                else:
                    f = -1
                votes[id(r)] = votes.get(id(r), 0) + f
        for _ in range(4):
            for regs in links:
                s = sum(votes.get(id(r), 0) for r in regs)
                for r in regs:
                    if votes.get(id(r), 0) == 0 and s:
                        votes[id(r)] = 0.1 if s > 0 else -0.1
        for r in self.allregs:
            if r[1] in (32, 64):
                r[2] = votes.get(id(r), 0) > 0

    # ---- driver ----------------------------------------------------------------------------------------------------------------------
    def translate(self):
        self.sh_off = 0
        self.scopes = [{}]
        self.allregs = []
        for st in self.decls:
            self.parse_var(st, 'module')
        stmts = []            # (scopes, pred, opc, ops) or ('label', name) markers
        seq = []
        scopes = [{}]
        nscope = 0
        body = self.body
        i, n = 0, len(body)
        tok = re.compile(r'\s*(?:([{}])|([\w$.]+)\s*:(?!:)|((?:[^;{}]|\{[^{};]*\})*?);)', re.S)
        # statements may contain {a, b} vectors; a '{' that starts a statement opens a scope
        while i < n:
            m = re.match(r'\s+', body[i:i + 4096])
            if m:
                i += m.end()
                continue
            ch = body[i]
            if ch == '{':
                nscope += 1
                scopes = scopes + [{}]
                scopes[-1][('sfx',)] = '_s%d' % nscope
                i += 1
                continue
            if ch == '}':
                scopes = scopes[:-1]
                i += 1
                continue
            m = re.compile(r'([\w$]+)\s*:(?!:)').match(body, i)
            if m:
                i = m.end()
                m2 = re.compile(r'\s*\.branchtargets\s+([^;]*);').match(body, i)
                if m2:
                    self.branch_tables[m[1]] = [x.strip() for x in m2[1].split(',')]
                    i = m2.end()
                    continue
                seq.append(('label', m[1]))
                continue
            j = body.index(';', i)
            st = body[i:j].strip()
            i = j + 1
            if not st:
                continue
            if re.match(r'\.(pragma|loc|file)\b', st):
                continue
            if st.startswith('.reg'):
                self.decl_reg(st, scopes)
                continue
            if st.startswith('.param'):
                m = re.match(r'\.param\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d+)\])?$', st)
                if not m:
                    raise Unsupported(st)
                self.call_params[m[3]] = max(self.call_params.get(m[3], 0), TSIZE[m[2]] * (int(m[4]) if m[4] else 1))
                continue
            if st.startswith('.shared') or st.startswith('.local') or st.startswith('.global') or st.startswith('.weak'):
                self.parse_var(st, 'entry')
                continue
            if st.startswith('.'):
                raise Unsupported('directive ' + st[:80])
            m = re.match(r'^@(!?)(%?[\w$]+)\s+(.*)$', st, re.S)
            pred = None
            if m:
                pred, st = (m[1] + m[2]), m[3].strip()
            m = re.match(r'^([a-z][\w.:$]*)\s*(.*)$', st, re.S)
            if not m:
                raise Unsupported('statement ' + st[:80])
            ops = split_top(' '.join(m[2].split()))
            if m[1].startswith('call') and ops and not ops[0].startswith('('):
                pass
            rec = (scopes, pred, m[1], ops)
            stmts.append(rec)
            seq.append(rec)
        self.dyn_off = align_up(self.sh_off, max([16] + list(self.dyn.values())))
        self.infer(stmts)
        self.slots = self.slot_atoms(stmts)
        # f32 flush-to-zero policy (see emu_rt.h)
        need_soft = False
        for _, _, opc, _ in stmts:
            q = opc.split('.')
            if q[0] in ('ld', 'st', 'mov', 'selp', 'atom', 'red', 'setp', 'min', 'max', 'neg', 'abs', 'mma', 'shfl'):
                continue
            if q[-1] == 'f64' or (q[0] == 'cvt' and 'f64' in q):
                need_soft = True
            if q[-1] == 'f32' and q[0] in ('add', 'sub', 'mul', 'fma', 'mad', 'div', 'rcp', 'sqrt', 'rsqrt', 'ex2', 'lg2') and 'ftz' not in q:
                need_soft = True
        self.soft_ftz = need_soft
        self.labels_seen = set()
        lines = []
        # Lanes of a warp only need to wait for each other in front of a shared load when some of them could still
        # have to execute an earlier shared store.
        quiet = self.quiet_loads(seq)
        for rec in seq:
            if rec[0] == 'label':
                self.labels_seen.add(rec[1])
                lines.append('%s:;' % cname(rec[1]))
                continue
            self.scopes, pred, opc, ops = rec
            text = (('@' + pred + ' ') if pred else '') + opc + ' ' + ', '.join(ops)
            self.maptext.append(text)
            try:
                c = self.ins(opc, list(ops))
            except Unsupported as e:
                raise Unsupported('%s   [instruction %d: %s]' % (e, self.pc, text[:300]))
            except (KeyError, IndexError, ValueError, TypeError, AssertionError) as e:
                raise Unsupported('%s %r   [instruction %d: %s]' % (type(e).__name__, e, self.pc, text[:300]))
            if self.pc in quiet:
                c = c.replace('lds<', 'ldsq<')
            if pred:
                c = 'if (%s) { %s }' % (self.psrc(pred), c)
            lines.append(c)
            self.pc += 1
        return self.emit(lines)

    def quiet_loads(self, seq):
        """Numbers of the shared loads that need no lockstep. Between two instructions that gather the whole warp a lane can
        be anywhere in the code that is reachable from the first one without passing another one. When such a region writes no
        shared memory, its loads see the same bytes in every order of the lanes. Inside a basic block a load is also quiet
        behind a lockstep load or a gathering instruction, up to the next store."""
        code, at = [], {}
        for rec in seq:
            if rec[0] == 'label':
                at[rec[1]] = len(code)
            else:
                code.append((rec[1], rec[2].split('.'), rec[3]))
        n, kind, succ, leaders = len(code), [], [], set(at.values())
        for i, (pred, q, ops) in enumerate(code):
            k, nx = '', [i + 1] if i + 1 < n else []
            if q[0] == 'ld' and 'shared' in q:
                k = 'load'
            elif (q[0] in ('st', 'atom', 'red') and 'global' not in q and 'local' not in q and 'param' not in q) or q[0] == 'cp':
                k = 'store'
            elif not pred and (q[:2] == ['bar', 'sync'] or q[0] in ('mma', 'ldmatrix') or (q[0] in ('shfl', 'vote') or q[:3] == ['bar', 'warp', 'sync']) and ops[-1] == '-1'):
                k = 'sync'
            if q[0] in ('bra', 'brx'):
                to = self.branch_tables.get(ops[1], []) if q[0] == 'brx' else ops[:1]
                nx = (nx if pred else []) + [at[x] for x in to if at.get(x, n) < n]
                leaders.add(i + 1)
            elif q[0] in ('ret', 'exit') and not pred:
                nx = []
            kind.append(k); succ.append(nx)
        quiet, loud, seen = set(), set(), set()
        for s in [0] + [i + 1 for i in range(n) if kind[i] == 'sync']:
            region, todo, stores, loads = set(), [s] if s < n else [], False, []
            while todo:
                i = todo.pop()
                if i in region:
                    continue
                region.add(i)
                if kind[i] == 'load':
                    loads.append(i)
                stores |= kind[i] == 'store'
                if kind[i] != 'sync':
                    todo += succ[i]
            seen.update(loads)
            if stores:
                loud.update(loads)
        quiet, aligned = seen - loud, False
        for i in range(n):
            q = code[i][1]
            if i in leaders:
                aligned = False
            if kind[i] == 'load':
                if aligned:
                    quiet.add(i)
                elif not code[i][0] and i not in quiet:
                    aligned = True
            elif kind[i] == 'store' or q[0] in ('bra', 'brx', 'ret', 'exit'):
                aligned = False
            elif kind[i] == 'sync':
                aligned = True
        return quiet

    def decl_reg(self, st, scopes):
        m = re.match(r'^\.reg\s+\.(\w+)\s+(.*)$', st, re.S)
        if not m:
            raise Unsupported(st)
        bits = 1 if m[1] == 'pred' else TSIZE.get(m[1], 0) * 8
        if bits not in (1, 8, 16, 32, 64):
            raise Unsupported('register type .' + m[1])
        sfx = scopes[-1].get(('sfx',), '')
        for nm in split_top(m[2]):
            mm = re.match(r'^([%\w$]+)<(\d+)>$', nm)
            if mm:
                scopes[-1][('fam', mm[1])] = (bits, sfx)
            else:
                r = [cname(nm.lstrip('%')) + '_v' + sfx, bits, False, None]
                scopes[-1][nm] = r
                self.allregs.append(r)

    def emit(self, lines):
        o = []
        if self.soft_ftz:
            o.append('#define EMU_SOFT_FTZ 1')
        o.append('#include "emu_rt.h"')
        if '%globaltimer' in self.body:
            # Monotone host nanoseconds for instrumentation. Never use as a GPU latency estimate.
            o.append('#include <time.h>')
            o.append('static inline u64 emu_globaltimer_ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); '
                     'return (u64)t.tv_sec * 1000000000ULL + t.tv_nsec; }')
        o.append('#define EMU_INVNEG32(x) ((s32)(x) < 0 ? ~(x) : (x))')
        o.append('#define EMU_INVNEG64(x) ((s64)(x) < 0 ? ~(x) : (x))')
        gv = sorted(self.gvars, key=lambda k: self.gvars[k])
        for i, nm in enumerate(gv):
            size, al, isc, data = self.gvar_defs[nm]
            if data:
                o.append('static const u8 gi_%d[] = {%s};' % (i, ','.join(map(str, data))))
        o.append('static EmuGVar emu_gvars[] = {%s{0,0,0,0,0,0,0}};' % ''.join(
            '{"%s", %d, %d, %d, %s, %d, 0}, ' % (nm, self.gvar_defs[nm][0], self.gvar_defs[nm][1], self.gvar_defs[nm][2],
                                                'gi_%d' % i if self.gvar_defs[nm][3] else '0', len(self.gvar_defs[nm][3]))
            for i, nm in enumerate(gv)))
        o.append('extern "C" __attribute__((visibility("hidden"))) void emu_entry(Thr* t) {')
        o.append('const u8* P = t->P; (void)P;')
        bytype = {}
        for r in self.allregs:
            if id(r) not in self.used_regs:
                continue
            t = 'bool' if r[1] == 1 else ({32: 'f32', 64: 'f64'}[r[1]] if r[2] else 'u%d' % r[1])
            bytype.setdefault(t, []).append(r[0])
        init = {'bool': 'false', 'f32': 'F(EMU_POISON32)', 'f64': 'D(0xBADDCAFEBADDCAFEull)', 'u8': '(u8)0xFE', 'u16': '(u16)0xCAFE',
                'u32': 'EMU_POISON32', 'u64': '0xBADDCAFEBADDCAFEull'}
        for t, names in bytype.items():
            for k in range(0, len(names), 16):
                o.append('%s %s;' % (t, ', '.join('%s = %s' % (x, init[t]) for x in names[k:k + 16])))
        for nm, (size, al) in self.locals.items():
            o.append('alignas(%d) u8 %s[%d];' % (max(al, 16), cname(nm), max(size, 1)))
        for nm, size in self.call_params.items():
            o.append('alignas(16) u8 %s[%d]; memset(%s, 0, sizeof %s);' % (cname(nm), size, cname(nm), cname(nm)))
        o += lines
        o.append('}')
        A = self.attrs
        o.append('static const u32 po[] = {%s0};' % ''.join('%d, ' % p[0] for p in self.param_list))
        o.append('static const u32 ps[] = {%s0};' % ''.join('%d, ' % p[1] for p in self.param_list))
        o.append('extern "C" __attribute__((visibility("default"))) const EmuKernelInfo emu_info = {EMU_ABI, %d, "%s", %d, po, ps, %d, %d, %d, %d, %d, %d, %d, emu_gvars, %d, emu_entry};' % (
            (0 if self.soft_ftz else 1) | (2 if self.coop else 0), self.name, len(self.param_list), self.param_bytes, self.sh_off, self.dyn_off,
            1 if self.dyn else 0, A.get('maxntid', 0), A.get('minnctapersm', 0), self.pc, len(gv)))
        return '\n'.join(o) + '\n'


def split_module(text):
    """-> (module level declarations, [(header, params, attrs, body)])"""
    text = strip_comments(text)
    decls, entries = [], []
    i, n = 0, len(text)
    while i < n:
        m = re.compile(r'\s+').match(text, i)
        if m:
            i = m.end()
            continue
        m = re.compile(r'\.(version|target|address_size)\b[^\n]*').match(text, i)
        if m:
            i = m.end()
            continue
        m = re.compile(r'(?:\.(?:visible|weak|extern|internal)\s+)*\.(entry|func)\b').match(text, i)
        if m:
            j = i
            depth = 0
            while text[j] != '{' and text[j] != ';':
                j += 1
            head = text[i:j]
            if text[j] == ';':
                i = j + 1
                continue
            k = j + 1
            depth = 1
            br = re.compile(r'[{}]')
            while depth:
                mm = br.search(text, k)
                depth += 1 if mm[0] == '{' else -1
                k = mm.end()
            if m[1] == 'func':
                raise Unsupported('.func definitions are not supported (force inline the function): ' + head[:200])
            entries.append((head, text[j + 1:k - 1]))
            i = k
            continue
        m = re.compile(r'\.(file|loc|section|pragma)\b').match(text, i)
        if m:
            if m[1] == 'section':
                raise Unsupported('debug sections')
            i = text.index('\n', i) if '\n' in text[i:] else n
            continue
        # variable declaration up to ';' at depth 0
        j = i
        depth = 0
        while text[j] != ';' or depth:
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
            j += 1
        decls.append(' '.join(text[i:j].split()))
        i = j + 1
    return decls, entries


def make_entry(decls, head, body):
    m = re.match(r'(?:\.(?:visible|weak|extern|internal)\s+)*\.entry\s+([\w$]+)\s*(?:\((.*?)\))?\s*(.*)$', head, re.S)
    if not m:
        raise Unsupported('entry header ' + head[:200])
    attrs = {}
    rest = m[3]
    for a in re.finditer(r'\.(\w+)\s*([\d,\s]*)', rest):
        if a[1] in ('maxntid', 'reqntid'):
            v = 1
            for x in re.findall(r'\d+', a[2]):
                v *= int(x)
            attrs['maxntid'] = v
        elif a[1] == 'minnctapersm':
            attrs['minnctapersm'] = int(re.findall(r'\d+', a[2])[0])
        elif a[1] in ('maxnreg', 'noreturn'):
            pass
        else:
            raise Unsupported('entry directive .' + a[1])
    e = Entry(decls, head, body, attrs)
    e.name = m[1]
    e.parse_params(m[2] or '')
    return e


def main():
    av = sys.argv[1:]
    if av and av[0] == '--check':
        bad = 0
        seen = {}
        for f in av[1:]:
            decls, ents = split_module(open(f).read())
            for head, body in ents:
                try:
                    make_entry(decls, head, body).translate()
                except Unsupported as e:
                    bad += 1
                    k = str(e).split('   [')[0]
                    if k not in seen:
                        print(re.sub(r'_Z\w{40,}?(?=_param|\b)', '_Z..', '%s: %s' % (f.split('/')[-1], e))[:400])
                    seen[k] = seen.get(k, 0) + 1
            print('%s: %d entries' % (f.split('/')[-1], len(ents)))
        for k, v in seen.items():
            print(re.sub(r'_Z\w{40,}?(?=_param|\b)', '_Z..', 'unsupported x%d: %s' % (v, k))[:300])
        sys.exit(1 if bad else 0)
    src, dst = av[0], av[1]
    try:
        decls, ents = split_module(open(src).read())
        if len(ents) != 1:
            raise Unsupported('expected one entry, found %d' % len(ents))
        e = make_entry(decls, *ents[0])
        out = e.translate()
    except Unsupported as ex:
        sys.stderr.write('ptx2cpp: %s: %s\n' % (src, ex))
        sys.exit(2)
    open(dst, 'w').write(out)
    if len(av) > 3 and av[2] == '--map':
        open(av[3], 'w').write('\n'.join(e.maptext) + '\n')


if __name__ == '__main__':
    main()
