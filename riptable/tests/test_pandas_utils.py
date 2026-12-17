import unittest

import pandas as pd

from riptable import Dataset
from riptable.Utils.pandas_utils import dataset_as_pandas_df, dataset_from_pandas_df


class TestPandasUtils(unittest.TestCase):
    def test_dataset_from_pandas_df_warn(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        with self.assertWarns(FutureWarning):
            dataset_from_pandas_df(df)

    def test_dataset_as_pandas_df_warn(self):
        ds = Dataset({"a": [1, 2, 3]})
        with self.assertWarns(FutureWarning):
            dataset_as_pandas_df(ds)


if __name__ == "__main__":
    tester = unittest.main()
