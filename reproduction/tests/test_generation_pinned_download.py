import io
import unittest

from reproduction.validate_training_data import download_pinned_generation


class FakeBlob:
    def __init__(self, name, generation):
        self.name = name
        self.generation = generation
        self.reload_preconditions = []
        self.download_preconditions = []

    def reload(self, *, if_generation_match):
        self.reload_preconditions.append(if_generation_match)

    def download_to_file(self, file_obj, *, if_generation_match, checksum):
        self.download_preconditions.append(if_generation_match)
        self.checksum = checksum
        file_obj.write(self.name.encode("utf-8"))


class FakeBucket:
    def __init__(self):
        self.selections = []
        self.blobs = {}

    def blob(self, name, *, generation):
        self.selections.append((name, generation))
        blob = FakeBlob(name, generation)
        self.blobs[name] = blob
        return blob


class DownloadPinnedGenerationTest(unittest.TestCase):
    def test_each_object_uses_its_own_generation_for_selection_and_precondition(self):
        bucket = FakeBucket()
        objects = (
            ("processed/v0.2/inrace.parquet", 1_791_843_299_594_119),
            ("processed/v0.2/race_quality.parquet", 1_791_843_299_074_933),
        )

        for name, generation in objects:
            download_pinned_generation(bucket, name, generation, io.BytesIO())

        self.assertEqual(bucket.selections, list(objects))
        for name, generation in objects:
            blob = bucket.blobs[name]
            self.assertEqual(blob.reload_preconditions, [generation])
            self.assertEqual(blob.download_preconditions, [generation])
            self.assertEqual(blob.checksum, "auto")


if __name__ == "__main__":
    unittest.main()
