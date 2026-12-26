"""Encode and check 2 history spans as 1 precision transition for K640.

This module only describes positions. All input spans are half-open
indices among FULL non-initial 640-key panels. Index 0 below is physical
panel 1 (the initial sink panel is always protected).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Visit:
    a:int
    b:int
    c:int=0
    d:int=0

    def validate(self,n):
        if not (0<n<=37):
            raise ValueError("Unexpected number of eligible history panels")
        if (self.a,self.b,self.c,self.d)==(0,0,0,0):
            return self
        if not (0<=self.a<self.b<=n and
                ((self.c,self.d)==(0,0) or self.b<self.c<self.d<=n)):
            raise ValueError("Expected one or two ordered disjoint ranges in full history")
        return self

    @property
    def length(self):
        return self.b-self.a+self.d-self.c

    def instruction(self,context,permute=True):
        if context not in (24576,32768):
            raise ValueError("Unexpected long context")
        self.validate((context-8192)//640-1)
        word=self.length+(self.a<<6)
        if permute and self.d:
            word+=((self.b-self.a)<<12)+((self.c-self.b)<<18)
            assert 0<word<1<<24
            return -word
        return word<<(12 if context==32768 else 0)

    def order(self,n):
        self.validate(n)
        v=list(range(n))
        if self.d:
            v[self.b:self.d]=v[self.c:self.d]+v[self.b:self.c]
        return v
