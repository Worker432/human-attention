import unittest
import numpy as np
from attention_comparison import run_condition, summarize, build_report


class ComparisonTests(unittest.TestCase):
    def test_baseline_preserves_model_history_and_is_reproducible(self):
        lengths=[]
        def density(history):
            lengths.append(len(history))
            return np.zeros((20,32))
        first=run_condition(density,(32,20),42,60,.8,4,False)
        second=run_condition(density,(32,20),42,60,.8,10,False)
        self.assertEqual(first,second)
        self.assertEqual(lengths[:6],[0,1,2,3,4,4])
        changed=run_condition(density,(32,20),42,60,.8,4,True)
        self.assertNotEqual(first['targets'],changed['targets'])
        self.assertEqual(first['metrics']['targets'],60)

    def test_grid_entropy_distinguishes_repeated_point_from_spatial_coverage(self):
        fixed=summarize([(.5,.5)]*48,['repeat']*48,[])
        covered=summarize([((x+.5)/8,(y+.5)/6) for y in range(6) for x in range(8)],['new']*48,[])
        self.assertEqual(fixed['spatial_entropy'],0)
        self.assertAlmostEqual(covered['spatial_entropy'],1)
        self.assertEqual(covered['unique_cells'],48)

    def test_unpaired_trials_are_rejected_and_difference_sign_is_explicit(self):
        def density(history):return np.zeros((20,32))
        a=run_condition(density,(32,20),42,10,.8,4,True)
        b=run_condition(density,(32,20),42,10,.8,4,False)
        with self.assertRaises(ValueError):build_report([a],{})
        report=build_report([a,b],{})
        self.assertAlmostEqual(report['paired_differences'][0]['return_share'],a['metrics']['return_share']-b['metrics']['return_share'])


if __name__=='__main__':unittest.main()
