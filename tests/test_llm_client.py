"""Check parsing of standard and gateway-wrapped chat responses."""

import io
import json
import unittest
from unittest.mock import patch

from topology_robustness.llm_client import chat


class ChatResponseTest(unittest.TestCase):
    def test_standard_and_wrapped_completions(self):
        completion = {
            'model': 'test-model',
            'choices': [{'message': {'content': '{"choice":"A01"}'}, 'finish_reason': 'stop'}],
            'usage': {'total_tokens': 5},
        }
        responses = (completion, {'success': True, 'data': completion})
        with patch.dict('os.environ', {'QWEN_API_KEY': 'test-key'}):
            for response in responses:
                with self.subTest(wrapped='data' in response):
                    stream = io.BytesIO(json.dumps(response).encode('utf-8'))
                    with patch('urllib.request.urlopen', return_value=stream):
                        result = chat([{'role': 'user', 'content': 'test'}], model='test-model', retries=0)
                    self.assertEqual(json.loads(result['text']), {'choice': 'A01'})
                    self.assertEqual(result['usage'], {'total_tokens': 5})
                    self.assertEqual(result['finish_reason'], 'stop')
