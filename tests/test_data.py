import io
from unittest.mock import patch

from src import data


def test_read_s3_csv_mocked(small_df):
    csv = small_df.to_csv(index=False).encode()

    class FakeClient:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(csv)}

    with patch.object(data, "get_s3_client", return_value=FakeClient()):
        df = data.read_s3_csv("bucket", "key.csv")
    assert df.shape == small_df.shape


def test_read_data_falls_back_to_local(small_df, tmp_path):
    path = tmp_path / "local.csv"
    small_df.to_csv(path, index=False)
    with patch.object(data, "read_s3_csv", side_effect=OSError("boom")):
        df = data.read_data("b", "k", str(path))
    assert len(df) == len(small_df)
