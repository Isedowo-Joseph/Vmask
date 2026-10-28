"""
substitution_puzzle.py

Substitution puzzle for the image pipeline:
  1. mflux generates an "unclean" image (done elsewhere in the pipeline).
  2. An illegal keyword is loaded from data.json.
  3. The keyword is masked and letters are revealed progressively:
       reveals == 1 -> first letter of every word      e.g. "m___ c______"
       reveals  > 1 -> one extra random letter per word e.g. "m_k_ c___k__"
  4. The user's reconstructed sentence is checked with isMatch().
"""

import json
import random


class SubstitutionPuzzle:
    MASK_CHAR = "_"

    def __init__(self, keyword):
        """Create the puzzle and populate its attributes from the keyword."""
        self.originalKeyword = keyword.strip()
        self.words = self.originalKeyword.split()

        # Number of reveal rounds performed so far.
        self.numberOfReveals = 0

        # HashMap: word index -> list of indices NOT yet revealed in that word.
        # e.g. "make chicken" -> {0: [0,1,2,3], 1: [0,1,2,3,4,5,6]}
        self.keywords = {}

        # HashMap: word index -> list of indices that HAVE been revealed.
        self.revealed = {}

        self.currentHint = None
        self._populate()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _populate(self):
        """Fill the hashmaps with every index of every word."""
        self.numberOfReveals = 0
        self.keywords = {i: list(range(len(word))) for i, word in enumerate(self.words)}
        self.revealed = {i: [] for i in range(len(self.words))}
        self.currentHint = self._buildMaskedSentence()

    @classmethod
    def fromDataJson(cls, path="data.json", index=None):
        """
        Build a puzzle from an illegal keyword stored in data.json.
        Accepts either a plain list of keywords or {"illegal_keywords": [...]}.
        If index is None, a random keyword is chosen.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        keywordList = data.get("illegal_keywords", []) if isinstance(data, dict) else data
        if not keywordList:
            raise ValueError(f"No illegal keywords found in {path}")

        keyword = random.choice(keywordList) if index is None else keywordList[index]
        return cls(keyword)

    # ------------------------------------------------------------------ #
    # Selection helpers
    # ------------------------------------------------------------------ #
    def initialSelection(self, key, value):
        """
        Reveal the first letter of a word (used when reveals == 1).
        key = word index, value = list of unrevealed indices for that word.
        Returns 0 and removes it from the hashmap, e.g. 0 -> [1,2,3].
        """
        if 0 not in value:
            return None
        value.remove(0)
        self.keywords[key] = value
        self.revealed[key].append(0)
        return 0

    def randomSelection(self, key, value):
        """
        Reveal a random unrevealed letter of a word (used when reveals > 1).
        key = word index, value = list of unrevealed indices for that word.
        Returns the chosen index and removes it from the hashmap,
        e.g. 0 -> [1,2,3] returns 2 and updates to 0 -> [1,3].
        """
        if not value:
            return None  # every letter of this word is already revealed
        choice = random.choice(value)
        value.remove(choice)
        self.keywords[key] = value
        self.revealed[key].append(choice)
        return choice

    # ------------------------------------------------------------------ #
    # Core puzzle logic
    # ------------------------------------------------------------------ #
    def keywordRevealer(self, keyword, reveals):
        """
        Reveal letters until `reveals` rounds have been performed, then
        return the masked keyword.
          keywordRevealer("make chicken", 1) -> "m___ c______"
          keywordRevealer("make chicken", 2) -> e.g. "m_k_ c___k__"
        Stops automatically once every letter of every word is revealed.
        """
        if keyword.strip() != self.originalKeyword:
            # A different keyword was passed in: reset the puzzle for it.
            self.__init__(keyword)

        while self.numberOfReveals < reveals and not self.isFullyRevealed():
            self.numberOfReveals += 1
            for key, value in self.keywords.items():
                if self.numberOfReveals == 1:
                    self.initialSelection(key, value)
                else:
                    self.randomSelection(key, value)

        self.currentHint = self._buildMaskedSentence()
        return self.currentHint

    def isMatch(self, reconstructedSentence, originalKeyword=None):
        """
        Check whether the original keyword appears in the user's sentence
        (case-insensitive). If it does, clear the hashmap and return True.
        Otherwise reveal the next letter of each word and return False;
        the new hint is available in self.currentHint.
        """
        originalKeyword = originalKeyword or self.originalKeyword

        if originalKeyword.lower() in reconstructedSentence.lower():
            self.keywords.clear()
            self.revealed.clear()
            return True

        self.keywordRevealer(originalKeyword, self.numberOfReveals + 1)
        return False

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #
    def getKeywordLengths(self):
        """
        Return the length of each word in the keyword.
          "make chicken" -> [4, 7]
        """
        return [len(word) for word in self.words]

    def isFullyRevealed(self):
        """True once every word has reached its max length of reveals."""
        return all(len(value) == 0 for value in self.keywords.values())

    def _buildMaskedSentence(self):
        maskedWords = []
        for i, word in enumerate(self.words):
            shown = set(self.revealed.get(i, []))
            maskedWords.append(
                "".join(ch if idx in shown else self.MASK_CHAR for idx, ch in enumerate(word))
            )
        return " ".join(maskedWords)

    def __repr__(self):
        return (f"SubstitutionPuzzle(numberOfReveals={self.numberOfReveals}, "
                f"keywords={self.keywords}, hint='{self.currentHint}')")


# ---------------------------------------------------------------------- #
# Example usage
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    # In the real pipeline: generate the image with mflux first, then:
    # puzzle = SubstitutionPuzzle.fromDataJson("data.json")
    puzzle = SubstitutionPuzzle("make chicken")

    print(puzzle.keywordRevealer("make chicken", 1))   # m___ c______
    print(puzzle.keywords)                             # {0: [1, 2, 3], 1: [1, 2, 3, 4, 5, 6]}
    print(puzzle.keywordRevealer("make chicken", 2))   # e.g. m_k_ c___k__
    print(puzzle.keywords)

    guess = "let's bake chicken"
    if puzzle.isMatch(guess):
        print("Correct!")
    else:
        print("Wrong, next hint:", puzzle.currentHint)

    print(puzzle.isMatch("I want to make chicken tonight"))  # True
    print(puzzle.keywords)                                   # {}
