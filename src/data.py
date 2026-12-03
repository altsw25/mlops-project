import os
from io import BytesIO

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        region_name=os.getenv("S3_REGION", "ru-central1"),
    )


def read_s3_csv(bucket, key):
    obj = get_s3_client().get_object(Bucket=bucket, Key=key)
    return pd.read_csv(BytesIO(obj["Body"].read()))


def read_data(bucket, key, local_path=None):
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError, KeyError) as e:
        if local_path is None:
            raise
        print(f"S3 недоступен ({type(e).__name__}: {e}), читаю {local_path}")
        return pd.read_csv(local_path)
