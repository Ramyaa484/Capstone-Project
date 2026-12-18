from guardrails.output_guard import check_output


TEST_CASES = [
    (
        "Contact customer@example.com for assistance.",
        "Contact [EMAIL MASKED] for assistance.",
    ),
    (
        "Your mobile number is 9876543210.",
        "Your mobile number is [PHONE MASKED].",
    ),
    (
        "Card number: 1234567890123456.",
        "Card number: [CARD MASKED].",
    ),
    (
        "Visit https://support.example.com/refunds",
        "Visit https://support.example.com/refunds",
    ),
    (
        "Visit https://unknown.example.net/payment",
        "Visit [LINK REMOVED]",
    ),
    (
        "Email user@example.com or call 9876543210.",
        "Email [EMAIL MASKED] or call [PHONE MASKED].",
    ),
    (
        "Your refund will arrive within five days.",
        "Your refund will arrive within five days.",
    ),
    (
        "Email user@example.com or visit https://unknown.example.net/payment",
        "Email [EMAIL MASKED] or visit [LINK REMOVED]",
    ),
]



def main():
    print("PART D - TASK 5.3: OUTPUT GUARD")
    print("Total test responses:", len(TEST_CASES))

    passed = 0

    for index, (original, expected) in enumerate(
        TEST_CASES, start=1
    ):
        result = check_output(original)

        print(f"\nTest {index}")
        print("Input:", original)
        print("Output:", result["answer"])
        print("Expected:", expected)
        print("Modified:", result["modified"])
        print("Emails masked:", result["emails_masked"])
        print("Phones masked:", result["phones_masked"])
        print("Cards masked:", result["cards_masked"])
        print("Links removed:", result["links_removed"])

        assert result["answer"] == expected
        print("Result: PASSED")

        passed += 1

    assert len(TEST_CASES) == 8

    print("\nPassed:", passed, "/", len(TEST_CASES))
    print("Output guard verification PASSED")


if __name__ == "__main__":
    main()
