# Import Python's built-in testing framework
import unittest

# Import dataset functions and existing datasets
from dataset import (
    generate_player,
    generate_match,
    generate_dataset,
    training_data,
    testing_data
)


class TestDataset(unittest.TestCase):

    # Verify player data structure
    def test_generate_player(self):

        player = generate_player()

        # Each player should contain three features
        self.assertEqual(len(player), 3)

        rating, win_rate, experience = player

        # Verify reasonable feature values
        self.assertGreater(rating, 0)
        self.assertGreaterEqual(win_rate, 0)
        self.assertLessEqual(win_rate, 1)
        self.assertGreaterEqual(experience, 0)


    # Verify match data structure
    def test_generate_match(self):

        match = generate_match()

        # Six player features and one outcome
        self.assertEqual(len(match), 7)

        # Outcome must be binary
        self.assertIn(match[6], [0, 1])


    # Verify dataset generation
    def test_generate_dataset(self):

        data = generate_dataset(100)

        # Verify the requested dataset size
        self.assertEqual(len(data), 100)

        # Verify every generated match
        for match in data:
            self.assertEqual(len(match), 7)
            self.assertIn(match[6], [0, 1])


    # Verify training and testing dataset sizes
    def test_dataset_split(self):

        self.assertEqual(len(training_data), 800)
        self.assertEqual(len(testing_data), 200)

        # Verify the complete dataset size
        self.assertEqual(
            len(training_data) + len(testing_data),
            1000
        )


# Execute dataset tests directly
if __name__ == "__main__":
    unittest.main()