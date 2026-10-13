import unittest
import numpy as np
import pandas as pd
from train_models import engineer


class FeatureTests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame([dict(Season=s,Round=r,DriverId=d,TeamId='team',GridPosition=g,
            FinishPosition=finish,QualiPosition=g,QualiGapPct=0.,PitLaneStart=0,
            QualiPositionMissing=0,Q1Missing=0) for s,r,d,g,finish in [
            (2022,1,'a',1,2),(2022,1,'b',2,4),(2022,2,'a',1,1),(2022,2,'b',2,5),
            (2022,3,'a',1,3),(2022,3,'b',2,6),(2023,1,'a',1,7),(2023,1,'b',2,8)]])

    def test_known_history_and_team_mean(self):
        out=engineer(self.sample());a=out[(out.Season==2022)&(out.Round==3)&(out.DriverId=='a')].iloc[0]
        self.assertEqual(a.DriverForm3,1.5);self.assertEqual(a.DriverPodiumRate3,1.0)
        self.assertEqual(a.TeamForm3,3.0);self.assertEqual(a.PriorRaceCount,2)

    def test_reset_and_order_independence(self):
        raw=self.sample();a=engineer(raw);b=engineer(raw.sample(frac=1,random_state=3))
        pd.testing.assert_frame_equal(a,b)
        first=a[(a.Season==2023)&(a.DriverId=='a')].iloc[0]
        self.assertEqual(first.PriorRaceCount,0);self.assertTrue(np.isnan(first.TeamForm3))

    def test_no_current_result_leakage(self):
        raw=self.sample();original=engineer(raw);raw.loc[(raw.Season==2022)&(raw.Round==2),'FinishPosition']=20
        alt=engineer(raw);use=(original.Season==2022)&(original.Round<=2)
        cols=['DriverForm3','DriverPodiumRate3','TeamForm3','PriorRaceCount']
        np.testing.assert_allclose(original.loc[use,cols],alt.loc[use,cols],equal_nan=True)

if __name__=='__main__':unittest.main()
