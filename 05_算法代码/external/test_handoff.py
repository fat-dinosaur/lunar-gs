"""Rehearse two public adapters with artificial daily products and a known shift in row numbers.

This offline test needs the three TS *labels* only. No real table, image, or claim.
"""
import unittest

from test_comparison import artificial
from one_comparison import allowed_records, decoder, flags, reduced, roster
from score_track import stats
from lalt_delivery.test_delivery import DeliveryTests
from lalt_score_io.test_decoder import DecoderTest


class Interface(unittest.TestCase):
    def test_merged_bytes(self):
        DecoderTest.setUpClass()
        DeliveryTests.setUpClass()
        a = DecoderTest()
        b = DeliveryTests()
        self.assertEqual(a.keys,roster())
        ts = {k:bytearray(v) for k,v in b.ts.items()}
        for p in a.packets:
            ts[p.observed.day][:162] = p.header
        for r in a.records:
            ts[r.day][r.offset+10:r.offset+162] = r.data[10:]
        ts = {k:bytes(v) for k,v in ts.items()}
        observations = decoder.decode_batch(a.receipt,a.keys,a.packets,allowed_records(a.keys,ts))
        pulse, pair = b.synthetic(ts=ts)
        self.assertEqual(len(pulse),154)
        self.assertEqual(len(pair),151)
        self.assertEqual([pulse[i]["rd_row"]-pulse[i]["row"] for i in (0,53,106)], [2,0,1])
        ref = reduced(observations,pulse,pair)
        self.assertEqual({q["height_m"] for q in ref},{-1234})
        self.assertTrue(all(q["state_verified"] for q in ref))
        self.assertEqual(sum(q["status_next"] is True for q in ref),151)
        rows,s = stats(artificial()[0],ref)
        self.assertEqual(len(rows),924)
        self.assertEqual(s["point"]["equal_pass_mae_m"]["gs"],1235.)
        self.assertEqual(s["point"]["equal_pass_gain_m"]["joint"],-2.)
        self.assertEqual(s["difference"]["evaluated"],147)
        self.assertEqual(s["candidate_only"]["protected_confirmed"]["evaluated"],96)


if __name__=="__main__":
    unittest.main(defaultTest="Interface")
