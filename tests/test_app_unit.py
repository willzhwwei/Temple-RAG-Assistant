"""Offline UI and demo-account checks; no model loads or database changes."""
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from student_data.student_store import authenticate_student, get_student_profile, load_students
from src.app_runtime import check_runtime


class AccountTests(unittest.TestCase):
    def test_all_demo_credentials_and_profiles(self):
        self.assertEqual(len(load_students()), 10)
        for student_id, raw in load_students().items():
            self.assertTrue(authenticate_student(student_id, '0000'))
            self.assertFalse(authenticate_student(student_id, 'wrong'))
            self.assertNotIn('password', raw)
            profile = get_student_profile(student_id)
            self.assertNotIn('password_hash', profile)
            self.assertNotIn('password', profile)
        self.assertEqual(get_student_profile('S003')['insurance_coverage'], 'Student Only')
        self.assertNotIn('insurance_plan', get_student_profile('S001'))
        self.assertFalse(authenticate_student('UNKNOWN', '0000'))


class RuntimeTests(unittest.TestCase):
    @patch('src.app_runtime.requests.get')
    def test_models_available_and_missing(self, get):
        get.return_value.json.return_value = {'models': [{'name': 'qwen3.5:9b'}, {'name': 'qwen3.5:4b'}]}
        check_runtime()
        get.return_value.json.return_value = {'models': []}
        with self.assertRaisesRegex(RuntimeError, 'ollama pull'):
            check_runtime()

    @patch('src.app_runtime.requests.get', side_effect=__import__('requests').ConnectionError)
    def test_ollama_unavailable(self, get):
        with self.assertRaisesRegex(RuntimeError, 'Start Ollama'):
            check_runtime()

    @patch('src.app_runtime.Path.is_file', return_value=False)
    def test_data_missing(self, exists):
        with self.assertRaisesRegex(RuntimeError, 'ChromaDB'):
            check_runtime()


class AppTests(unittest.TestCase):
    def setUp(self):
        fake = ModuleType('src.rag')
        self.ask = Mock(return_value={'answer': 'Demo answer.', 'confidence': {'level': 'HIGH', 'reasons': ['Evidence matches.']}, 'sources': ['https://www.temple.edu/']})
        fake.ask_assistant = self.ask
        self.modules = patch.dict(sys.modules, {'src.rag': fake})
        self.modules.start()
        self.runtime = patch('src.app_runtime.check_runtime')
        self.runtime.start()
        self.app = AppTest.from_file('app.py').run()

    def tearDown(self):
        self.runtime.stop()
        self.modules.stop()

    def login(self, sid='S003', password='0000'):
        # Locate by label: main/sidebar element ordering can differ.
        for widget in self.app.text_input:
            if widget.label == 'Student ID': widget.set_value(sid)
            if widget.label == 'Password': widget.set_value(password)
        next(b for b in self.app.button if b.label == 'Log in').click().run()

    def ask_question(self, text='What is my coverage?'):
        next(w for w in self.app.text_input if w.label == 'Ask a Question').set_value(text)
        next(b for b in self.app.button if b.label == 'Ask Assistant').click().run()

    def test_guest_display_and_rerun(self):
        self.assertFalse(self.app.exception)
        self.ask_question()
        self.ask.assert_called_once_with('What is my coverage?', student_id=None)
        self.assertIn('Demo answer.', [m.value for m in self.app.markdown])
        self.assertTrue(any('Confidence: HIGH' in t.value for t in self.app.text))
        self.assertEqual(self.app.get('link_button')[0].proto.url, 'https://www.temple.edu/')
        self.app.run()
        self.assertIsNotNone(self.app.session_state['result'])
        self.ask_question('')
        self.assertIsNotNone(self.app.session_state['result'])
        self.assertTrue(self.app.warning)

    def test_login_personalization_logout(self):
        self.login()
        self.assertEqual(self.app.session_state['student_id'], 'S003')
        self.assertFalse(self.app.selectbox)
        self.assertTrue(any('Student Only' in t.value for t in self.app.text))
        self.ask_question()
        self.ask.assert_called_once_with('What is my coverage?', student_id='S003')
        next(b for b in self.app.button if b.label == 'Log out').click().run()
        self.assertIsNone(self.app.session_state['student_id'])
        self.assertIsNone(self.app.session_state['result'])
        self.assertFalse(self.app.exception)

    def test_rejected_login(self):
        for sid, password in [('S001', 'wrong'), ('UNKNOWN', '0000')]:
            self.login(sid, password)
            self.assertIsNone(self.app.session_state['student_id'])
            self.assertTrue(self.app.error)

    def test_failure_preserves_answer(self):
        self.ask_question()
        previous = self.app.session_state['result']
        self.ask.side_effect = RuntimeError('Model unavailable')
        self.ask_question('Another question')
        self.assertTrue(self.app.error)
        self.assertEqual(self.app.session_state['result'], previous)
        self.assertFalse(self.app.exception)



class IntegrationTests(unittest.TestCase):
    def test_real_profile_context_without_model_loading(self):
        # Execute the actual pure profile helper without importing global models.
        import ast
        from pathlib import Path
        tree = ast.parse(Path('src/rag.py').read_text())
        nodes = [node for node in tree.body if
                 (isinstance(node, ast.FunctionDef) and node.name == 'get_student_context') or
                 (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PROFILE_FIELDS' for t in node.targets))]
        namespace = {'get_student_profile': get_student_profile}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'src/rag.py', 'exec'), namespace)
        context = namespace['get_student_context']('S003')
        self.assertEqual(context['insurance_coverage'], 'Student Only')
        self.assertEqual(context['visa_status'], 'F-1')
        self.assertNotIn('password_hash', context)
        self.assertEqual(namespace['get_student_context'](None), {})

    def test_cli_guest_and_authenticated_entry(self):
        import main
        fake = ModuleType('src.rag')
        fake.interactive_rag = Mock()
        with patch.dict(sys.modules, {'src.rag': fake}), patch('src.app_runtime.check_runtime'):
            with patch('builtins.input', return_value='guest'):
                main.main()
            fake.interactive_rag.assert_called_with(student_id=None, authenticated=True)
            with patch('builtins.input', return_value='S001'), patch('main.getpass', return_value='0000'):
                main.main()
            fake.interactive_rag.assert_called_with(student_id='S001', authenticated=True)

if __name__ == '__main__':
    unittest.main()
