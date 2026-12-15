import unittest
import numpy as np
from attention_comparison import run_condition, build_strength_report, summarize
from live_attention import AttentionMemory


class StrengthComparisonTests(unittest.TestCase):
    def test_default_strength_is_preserved_and_weaker_penalty_is_smaller(self):
        strong=AttentionMemory(strength=8);normal=AttentionMemory();weak=AttentionMemory(strength=2.5)
        for memory in (strong,normal,weak):memory.add(.5,.5,0)
        off=AttentionMemory(strength=0.)
        off.add(.5,.5,0)
        self.assertEqual(float(off.penalty(101,101,0).max()),0.)
        self.assertAlmostEqual(normal.penalty(101,101,0)[50,50],5.)
        self.assertLess(weak.penalty(101,101,0).max(),normal.penalty(101,101,0).max())
        self.assertGreater(strong.penalty(101,101,0).max(),normal.penalty(101,101,0).max())

    def test_all_strengths_are_paired_and_missing_trial_is_rejected(self):
        conditions=[dict(key='off',strength=0.),dict(key='weak',strength=2.5),dict(key='current',strength=5.),dict(key='strong',strength=8.)]
        trials=[]
        for condition in conditions:
            for seed in (42,43):
                t=run_condition(lambda _:np.zeros((20,32)),(32,20),seed,10,.8,4,condition['strength']>0,strength=condition['strength'])
                t['condition']=condition['key'];trials.append(t)
        config=dict(conditions=conditions,seeds=[42,43])
        report=build_strength_report(trials,config)
        self.assertEqual(len(report['means']),4)
        self.assertEqual(len(report['paired_differences']['weak']),2)
        with self.assertRaises(ValueError):build_strength_report(trials[:-1],config)

    def test_jump_distance_is_fraction_of_image_diagonal(self):
        metrics=summarize([(0,0),(1,1)],['new','new'],[],(320,240))
        self.assertAlmostEqual(metrics['mean_jump_fraction'],1.)


if __name__=='__main__':unittest.main()
