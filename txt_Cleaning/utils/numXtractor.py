num_sym = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

num_teen = {
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
    18: "eighteen", 19: "nineteen"
}

ten_mul = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"
}

scale_words = [
    "", "thousand", "million", "billion", "trillion", "quadrillion",
    "quintillion", "sextillion", "septillion"
]


class NumberToTextConverter:
    def __init__(self, number: int):
        self.number = number

    def convert(self) -> str:
        if self.number == 0:
            return "zero"

        groups = self._split_into_groups(self.number)
        words = []

        for i, group_val in enumerate(groups):
            if group_val == 0:
                continue

            group_words = self._three_digit_to_words(group_val)
            scale_index = len(groups) - i - 1
            scale = scale_words[scale_index]

            if scale:
                words.append(f"{group_words} {scale}")
            else:
                words.append(group_words)

        # Handle "and" before the last group if appropriate
        if len(words) > 1 and "hundred" not in words[-1]:
            last = words.pop()
            words[-1] += f" and {last}"

        return ' '.join(words)

    @staticmethod
    def _split_into_groups(num: int):
        """Split number into groups of 3 digits from right."""
        num_str = str(num).zfill(((len(str(num)) + 2) // 3) * 3)
        return [int(num_str[i:i + 3]) for i in range(0, len(num_str), 3)]

    @staticmethod
    def _three_digit_to_words(n: int) -> str:
        assert 0 <= n < 1000
        words = []

        hundreds = n // 100
        remainder = n % 100

        if hundreds:
            words.append(num_sym[hundreds])
            words.append("hundred")
            if remainder:
                words.append("and")

        if 10 <= remainder <= 19:
            words.append(num_teen[remainder])
        else:
            tens = (remainder // 10) * 10
            units = remainder % 10

            if tens:
                words.append(ten_mul.get(tens, ""))
            if units:
                words.append(num_sym[units])

        return ' '.join([w for w in words if w])
