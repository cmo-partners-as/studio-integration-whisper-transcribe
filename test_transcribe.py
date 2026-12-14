"""python -m unittest : tests the subtitle formatting; the speech model itself is not needed."""
import unittest

from transcribe import chunk_words, fmt_ts


def words(text, start=0.0, step=0.4):
    out, t = [], start
    for w in text.split():
        out.append((t, t + step * 0.9, w))
        t += step
    return out


class Tests(unittest.TestCase):
    def test_timestamp(self):
        self.assertEqual(fmt_ts(3661.5), "01:01:01,500")

    def test_splits_at_sentence_end_and_max_words(self):
        cues = chunk_words(words("One two three four five. Six seven"))
        self.assertEqual([c[2] for c in cues], ["One two three four", "five", "Six seven"])

    def test_pause_starts_new_line(self):
        w = words("hello there") + words("again friend", start=5.0)
        cues = chunk_words(w)
        self.assertEqual([c[2] for c in cues], ["hello there", "again friend"])

    def test_min_duration(self):
        cues = chunk_words([(1.0, 1.05, "Hi.")])
        self.assertGreaterEqual(cues[0][1] - cues[0][0], 0.3)


if __name__ == "__main__":
    unittest.main()
