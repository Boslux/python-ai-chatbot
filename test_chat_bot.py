import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from chat_bot import ChatBox


class ChatBoxTests(unittest.TestCase):
    def test_stream_and_summary_preserve_messages_and_count_usage(self):
        bot = ChatBox.__new__(ChatBox)
        bot.messages = [{"role": "system", "content": "instructions"}]
        bot.messages += [{"role": "user", "content": str(i)} for i in range(5)]
        bot.iteration = 5
        bot.total_tokens = bot.input_tokens = bot.output_tokens = 0
        bot.usage_incomplete = False
        usage = SimpleNamespace(total_tokens=5, prompt_tokens=3, completion_tokens=2)
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="reply"))], usage=None)
        usage_chunk = SimpleNamespace(choices=[], usage=usage)
        summary = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="summary"))], usage=usage)
        bot.llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=[iter([chunk, usage_chunk]), summary])
        )))

        with patch("chat_bot.time.sleep"):
            bot.bot("hello")

        self.assertTrue(all(isinstance(message, dict) for message in bot.messages))
        self.assertEqual([message["content"] for message in bot.messages],
                         ["instructions", bot.messages[1]["content"], "hello", "reply"])
        self.assertIn("summary", bot.messages[1]["content"])
        self.assertEqual((bot.total_tokens, bot.input_tokens, bot.output_tokens), (10, 6, 4))
        self.assertFalse(bot.usage_incomplete)

    def test_missing_usage_is_reported_as_incomplete(self):
        bot = ChatBox.__new__(ChatBox)
        bot.usage_incomplete = False
        bot.track_usage(None)
        self.assertTrue(bot.usage_incomplete)


if __name__ == "__main__":
    unittest.main()
