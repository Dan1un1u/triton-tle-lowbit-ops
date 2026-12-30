import unittest
import random
from ffn_producer_packet import send,receive
from ffn_word_distance import send as original,receive as decode


class PacketTest(unittest.TestCase):
    def test_distance(self):
        g=random.Random(291)
        for _ in range(2048):
            h=[g.randrange(32640)|(g.randrange(2)<<15)for _ in range(16)]
            q=send(h)
            self.assertTrue(all(0<=w<1<<32 for part in q for w in part))
            self.assertEqual(receive(q),decode(original(h)))

    def test_signs(self):
        for h in [0,128,1022,1023,1024,2048,16384,32639]:
            for s in (0,32768):
                words=[s|h]+[(32768-s)|max(0,h-j) for j in (0,1,129,1021,1022,1023,1024,1025,1026,1027,1028,1029,1030,1031,32767)]
                self.assertEqual(receive(send(words)),decode(original(words)))


if __name__=="__main__":unittest.main()
