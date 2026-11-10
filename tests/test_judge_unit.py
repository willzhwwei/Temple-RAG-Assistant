"""Offline regression tests; run with unittest discovery."""
import ast
import json
import re
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.judge import parse_result, quote_exists, judge_case, quote_candidates
from src.confidence import evaluate_confidence


def claim(label='SUPPORTED', reason='Established by evidence.'):
    return dict(claim='Access costs 20 credits.', answer_quote='Access costs 20 credits.',
                label=label, evidence_quote='Access costs 20 credits.', reason=reason)


def response(claims=None, **metadata):
    return dict(done=True, done_reason='stop', message={
        'content': json.dumps({'claims': claims if claims is not None else [claim()]})}, **metadata)


class JudgeTests(unittest.TestCase):
    answer = 'Access costs 20 credits.'
    evidence = answer

    def test_quote_normalization(self):
        self.assertTrue(quote_exists('Costs 20\ncredits', 'Costs 20  credits'))
        self.assertTrue(quote_exists('café', 'cafe\u0301'))
        for quote in ['Costs 30 credits', 'costs 20 credits', 'Costs credits', 'Costs ... credits', '']:
            self.assertFalse(quote_exists(quote, 'Costs 20 credits'))

    def test_candidates_preserve_multiline_context(self):
        source = 'Members only.\nCost: 12 tokens per day.\n\nOther terms apply.'
        candidates = quote_candidates(source)
        self.assertIn(source, candidates)
        self.assertIn('Members only.\nCost: 12 tokens per day.', candidates)
        self.assertTrue(all(candidate in source for candidate in candidates))

    @patch('src.judge.requests.post')
    def test_confidence_keeps_multiple_problem_reasons(self, post):
        post.return_value.json.return_value = response([
            claim('INSUFFICIENT', 'Missing period.'),
            claim('CONTRADICTED', 'Wrong eligibility.')])
        result = evaluate_confidence('Cost?', self.answer, [self.evidence])
        self.assertEqual(result['level'], 'LOW')
        self.assertEqual(len(result['reasons']), 2)

    def test_invalid_quote_rejects_whole_evaluation(self):
        bad = claim(); bad['evidence_quote'] = 'Access is free.'
        with self.assertRaises(ValueError):
            parse_result(response([claim(), bad]), self.answer, self.evidence)

    def test_incomplete_and_missing_completion(self):
        for change in [dict(done=False), dict(done_reason='length'), dict(done_reason=None),
                       dict(done=None), dict(message={'content': '{"claims": ['})]:
            data = response(); data.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_result(data, self.answer, self.evidence)

    def test_missing_fields_and_empty_claims(self):
        for claims in [[], [{}], [dict(claim(), reason='')]]:
            with self.subTest(claims=claims), self.assertRaises(ValueError):
                parse_result(response(claims), self.answer, self.evidence)

    def test_multiple_problem_reasons_and_precedence(self):
        claims = [claim(), claim('INSUFFICIENT', 'Missing unit.'),
                  claim('CONTRADICTED', 'Wrong eligibility.')]
        result = parse_result(response(claims), self.answer, self.evidence)
        self.assertEqual(result['label'], 'CONTRADICTED')
        self.assertEqual(len(result['reasons']), 2)
        self.assertIn('Missing unit.', result['reason'])
        self.assertIn('Wrong eligibility.', result['reason'])

    def test_missing_qualification_is_not_promoted_by_number_match(self):
        # Parser contract, not proof of the model's semantic accuracy.
        item = claim('INSUFFICIENT', 'Missing per-week and members-only qualifications.')
        item['evidence_quote'] = ''
        result = parse_result(response([item]), self.answer,
                              'Access costs 20 credits per week for members only.')
        self.assertEqual(result['label'], 'INSUFFICIENT')

    @patch('src.judge.requests.post')
    def test_single_call_schema_and_budget(self, post):
        post.return_value.json.return_value = response()
        result = judge_case(dict(question='Cost?', answer=self.answer, evidence=self.evidence))
        self.assertEqual(result['attempts'], 1)
        properties = post.call_args.kwargs['json']['format']['properties']['claims']['items']['properties']
        self.assertEqual(properties['answer_quote']['enum'], [self.answer])
        self.assertEqual(properties['evidence_quote']['enum'], ['', self.evidence])
        self.assertEqual(post.call_args.kwargs['json']['options']['num_predict'], 2048)

    @patch('src.judge.requests.post')
    def test_invalid_or_truncated_remains_unavailable_without_retry(self, post):
        bad = claim(); bad['evidence_quote'] = 'Invented text'
        truncated = response(); truncated['done_reason'] = 'length'
        for data in [response([bad]), truncated]:
            post.reset_mock()
            post.return_value.json.return_value = data
            result = evaluate_confidence('Cost?', self.answer, [self.evidence])
            self.assertEqual(result['level'], 'UNAVAILABLE')
            self.assertEqual(post.call_count, 1)

    @patch('src.judge.requests.post')
    def test_profile_is_separate_from_evidence(self, post):
        post.return_value.json.return_value = response()
        evaluate_confidence('My cost?', self.answer, [self.evidence],
                            student_profile={'parking_plan': 'Example plan', 'password': 'secret'})
        payload = post.call_args.kwargs['json']
        self.assertIn('Example plan', payload['messages'][1]['content'])
        self.assertNotIn('secret', payload['messages'][1]['content'])
        self.assertNotIn('Example plan', str(payload['format']))
        bad = claim(); bad['evidence_quote'] = 'Example plan'
        post.return_value.json.return_value = response([bad])
        result = evaluate_confidence('My cost?', self.answer, [self.evidence],
                                     student_profile={'parking_plan': 'Example plan'})
        self.assertEqual(result['level'], 'UNAVAILABLE')

    @patch('src.judge.requests.post')
    def test_confidence_mapping(self, post):
        for labels, level in [(['SUPPORTED'], 'HIGH'),
                              (['SUPPORTED', 'INSUFFICIENT'], 'MEDIUM'),
                              (['CONTRADICTED'], 'LOW'), (['INSUFFICIENT'], 'LOW')]:
            post.return_value.json.return_value = response([claim(label) for label in labels])
            with self.subTest(labels=labels):
                result = evaluate_confidence('Cost?', self.answer, [self.evidence])
                self.assertEqual(result['level'], level)
                self.assertTrue(result['reasons'])



class RagOfflineTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / 'src/rag.py').read_text())
        names = {'get_source_url', 'ask_rag'}
        isolated = ast.Module(body=[node for node in tree.body
                                   if isinstance(node, ast.FunctionDef) and node.name in names],
                              type_ignores=[])
        self.env = dict(PROJECT_ROOT=root, json=json, re=re,
                        PROFILE_FIELDS={'parking_plan', 'student_level'},
                        get_student_context=Mock(return_value={'student_level': 'Graduate'}),
                        retrieve_documents=Mock(return_value=(['Program: Example'], [{}])),
                        generate_answer=Mock(return_value='Which parking plan do you use?'))
        exec(compile(isolated, 'src/rag.py', 'exec'), self.env)

    def test_source_header_formats_and_path_guard(self):
        read = self.env['get_source_url']
        for name in ['tuition_rates', 'tuition_rates_structured', 'tuition_rates_table']:
            self.assertTrue(read('scraped_data/Tuition&Payment/' + name + '.txt').startswith('https://'))
        for path in ['../outside.txt', '/etc/passwd', None, 'scraped_data/missing.txt']:
            self.assertIsNone(read(path))

    def test_missing_profile_and_applicability_prompt_contract(self):
        result = self.env['ask_rag']('How much is my parking plan?', student_id='example')
        prompt = self.env['generate_answer'].call_args.args[0]
        data = json.loads(prompt.split('Input data:')[1].split('Answer:')[0])
        self.assertEqual(data['missing_profile_fields'], ['parking_plan'])
        self.assertIn('resolve the needed', prompt)
        self.assertIn('A school/program name alone does not establish student level', prompt)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[2], ['Program: Example'])

if __name__ == '__main__':
    unittest.main()
