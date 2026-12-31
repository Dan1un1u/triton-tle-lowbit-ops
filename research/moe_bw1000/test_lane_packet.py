"""Check emitted packed instructions against the eight-value code book."""
import random
import re
import unittest
from ffn_producer_packet import private_packet,emit,BASE
from message_width import three_words

def emulate(values,offset=0):
    """Only the integer subset of private_packet. No device claims."""
    mask=(1<<32)-1
    regs={"v13":offset}
    stores={}
    for i in range(4):
        regs[f"v{9+i}"]=values[i*2]|values[i*2+1]<<16
    def val(t):
        return regs[t] if t.startswith("v") else int(t,0)
    def sign(v,width):
        s=1<<(width-1)
        return (v^s)-s
    def half(v,j):
        return v>>(16*j)&65535
    for line in private_packet(9,"v13","s[20:23]").strip().splitlines():
        op,args=line.split(None,1)
        tail=args.split(" op_sel:")
        dst,*words=tail[0].split(", ")
        if op.startswith("buffer_store"):
            ids=list(map(int,re.findall(r"\d+",dst)))
            stores[val(words[0])]=tuple(regs[f"v{n}"] for n in ids)
            continue
        a,b,c=([val(t)for t in words]+[0,0])[:3]
        if op.startswith("v_pk_"):
            v=0
            select=[[0,0],[1,1]]
            if len(tail)==2:
                p,q,u,w=map(int,re.findall(r"[01]",tail[1]))
                select=[[p,q],[u,w]]
            for j,(i,k) in enumerate(select):
                x,y=half(a,i),half(b,k)
                if op=="v_pk_mad_i16":z=sign(x,16)*sign(y,16)+half(c,j)
                elif op=="v_pk_max_u16":z=max(x,y)
                elif op=="v_pk_max_i16":z=max(sign(x,16),sign(y,16))
                elif op=="v_pk_min_u16":z=min(x,y)
                elif op=="v_pk_sub_u16":z=x-y
                else:raise ValueError(op)
                v|=(z&65535)<<(16*j)
        elif op=="v_ashrrev_i32_e32":v=sign(b,32)>>a
        elif op=="v_add_u32_e32":v=a+b
        elif op=="v_and_b32_e32":v=a&b
        elif op=="v_mov_b32_e32":v=a
        elif op=="v_lshrrev_b32_e32":v=b>>a
        elif op=="v_xor_b32_e32":v=a^b
        elif op=="v_bfi_b32":v=(a&b)|(~a&c)
        elif op=="v_bfe_u32":v=(a>>b)&((1<<c)-1)
        elif op=="v_lshl_or_b32":v=(a<<b)|c
        else:raise ValueError(op)
        regs[dst]=v&mask
    return stores


class TestPrivate(unittest.TestCase):
    def test_addresses_and_bits(self):
        r=random.Random(256)
        for k in range(640):
            h=r.choice([0,1,127,128,1023,1024,16384,32639,r.randrange(32640)])
            a=[max(0,h-r.choice([0,1,1022,1023,1024,r.randrange(32640)])) for j in range(8)]
            a[k%8]=h
            if k<8:a=[(h if i==k else 0) for i in range(8)]
            a=[x|(r.randrange(2)<<15) for x in a]
            addr=r.randrange(BASE//8)*16
            x,y,z=three_words(a)
            self.assertEqual(emulate(a,addr),{addr//2:(x,y),BASE+addr//4:(z,)})
        self.assertTrue(all(k>=2**31 for k in emulate([0]*8,0x80000000)))
    def test_no_other_lane(self):
        for v in (4,9,17,21):
            s=emit(v,"v0","s[0:3]","private")
            self.assertNotIn("dpp",s)
            self.assertNotIn("ds_",s)
            self.assertEqual(s.count("buffer_store_"),2)


if __name__=="__main__":unittest.main()
