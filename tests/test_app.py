import asyncio
import json
import os
import random
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app import ProviderError, create_app, generate_reply, ollama_base


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "test.db"
        self.app = create_app(self.path)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.client.__exit__, None, None, None)

    def agent(self, name="Analyst", provider="ollama"):
        response = self.client.post("/api/agents", json={
            "name": name, "provider": provider, "model": "llama3.2",
            "system_prompt": "Be analytical.",
        })
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    def wait_done(self, conversation_id):
        for _ in range(100):
            result = self.client.get(f"/api/conversations/{conversation_id}").json()
            if result["status"] != "running":
                return result
            time.sleep(.01)
        self.fail("Conversation did not finish")

    def test_rounds_order_and_persistence(self):
        ids = [self.agent("First"), self.agent("Second")]

        async def reply(client, agent, topic, history):
            return f'{agent["name"]}: reply {len(history) + 1}'

        with patch("app.generate_reply", side_effect=reply):
            response = self.client.post("/api/conversations", json={"topic": "Plan a city", "agent_ids": ids, "rounds": 2})
            self.assertEqual(response.status_code, 201)
            conversation = self.wait_done(response.json()["id"])
        self.assertEqual(conversation["status"], "completed")
        self.assertEqual([m["agent_id"] for m in conversation["messages"]], ids * 2)
        self.assertEqual([m["round"] for m in conversation["messages"]], [1, 1, 2, 2])
        self.client.request("DELETE", f"/api/agents/{ids[0]}", json={})
        self.assertEqual(len(self.client.get(f'/api/conversations/{conversation["id"]}').json()["messages"]), 4)
        with TestClient(create_app(self.path)) as restarted:
            self.assertEqual(len(restarted.get(f'/api/conversations/{conversation["id"]}').json()["messages"]), 4)

    def test_stop_and_single_active_conversation(self):
        ids = [self.agent(), self.agent("Skeptic")]

        async def slow_reply(*args):
            await asyncio.sleep(30)
            return "Too late"

        with patch("app.generate_reply", side_effect=slow_reply):
            body = {"topic": "Test stop", "agent_ids": ids, "rounds": 2}
            conversation = self.client.post("/api/conversations", json=body).json()
            self.assertEqual(self.client.post("/api/conversations", json=body).status_code, 409)
            result = self.client.post(f'/api/conversations/{conversation["id"]}/stop', json={})
            self.assertEqual(result.json()["status"], "stopped")
            saved = self.client.get(f'/api/conversations/{conversation["id"]}').json()
            self.assertEqual(saved["status"], "stopped")
            self.assertEqual(saved["messages"], [])
            self.assertEqual(self.client.post("/api/conversations", json=body).status_code, 201)

    def test_provider_failure_is_saved(self):
        ids = [self.agent(), self.agent("Second")]
        with patch("app.generate_reply", side_effect=ProviderError("Ollama is unavailable.")):
            result = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": ids}).json()
            saved = self.wait_done(result["id"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(saved["error"], "Ollama is unavailable.")

    def test_reset_clears_saved_data_persistently_and_workspace_remains_usable(self):
        ids = [self.agent(), self.agent("Second")]
        with patch("app.generate_reply", return_value="Saved reply"):
            result = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": ids, "rounds": 1}).json()
            self.assertEqual(len(self.wait_done(result["id"])["messages"]), 2)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            self.assertEqual(self.client.post("/api/reset", json={"confirmation": "RESET"}).json(), {"reset": True})
            self.assertTrue(self.client.get("/api/providers").json()[0]["ready"])
        self.assertEqual(self.client.get("/api/agents").json(), [])
        self.assertEqual(self.client.get("/api/conversations").json(), [])
        self.assertEqual(self.client.get(f'/api/conversations/{result["id"]}').status_code, 404)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
        with TestClient(create_app(self.path)) as restarted:
            self.assertEqual(restarted.get("/api/agents").json(), [])
            self.assertEqual(restarted.get("/api/conversations").json(), [])
        ids = [self.agent("New one"), self.agent("New two")]
        with patch("app.generate_reply", return_value="New reply"):
            result = self.client.post("/api/conversations", json={"topic": "New", "agent_ids": ids, "rounds": 1}).json()
            self.assertEqual(self.wait_done(result["id"])["status"], "completed")

    def test_reset_cancels_active_request_before_clearing(self):
        ids = [self.agent(), self.agent("Second")]
        cancelled = []

        async def slow_reply(*args):
            try:
                await asyncio.sleep(30)
            finally:
                cancelled.append(True)

        with patch("app.generate_reply", side_effect=slow_reply):
            self.client.post("/api/conversations", json={"topic": "Running", "agent_ids": ids})
            response = self.client.post("/api/reset", json={"confirmation": "RESET"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(cancelled, [True])
        self.assertEqual(self.client.get("/api/conversations").json(), [])
        self.assertEqual(self.client.get("/api/agents").json(), [])
        self.assertEqual(self.client.post("/api/reset", json={"confirmation": "RESET"}).status_code, 200)

    def test_reset_requires_confirmation_and_same_origin(self):
        self.agent()
        for body in ({}, {"confirmation": "reset"}, {"confirmation": True}):
            self.assertEqual(self.client.post("/api/reset", json=body).status_code, 422)
        self.assertEqual(self.client.post("/api/reset", json={"confirmation": "RESET"}, headers={"Origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(self.client.post("/api/reset", content='{"confirmation":"RESET"}').status_code, 415)
        self.assertEqual(len(self.client.get("/api/agents").json()), 1)

    def test_validation_and_json_origin_policy(self):
        valid = {"name": "Agent", "provider": "ollama", "model": "llama3.2"}
        for overrides in ({"name": " "}, {"provider": "unknown"}, {"model": "../ bad"}, {"system_prompt": "x" * 4001}):
            self.assertEqual(self.client.post("/api/agents", json={**valid, **overrides}).status_code, 422)
        ids = [self.agent(), self.agent("Other")]
        for rounds in (0, 21, 1.5, True):
            self.assertEqual(self.client.post("/api/conversations", json={"topic": "Topic", "agent_ids": ids, "rounds": rounds}).status_code, 422)
        self.assertEqual(self.client.post("/api/conversations", json={"topic": "Topic", "agent_ids": [ids[0]] * 2}).status_code, 422)
        rejected = self.client.post("/api/agents", json=valid, headers={"Origin": "https://evil.example"})
        self.assertEqual(rejected.status_code, 403)
        self.assertIn("content-security-policy", rejected.headers)
        self.assertEqual(self.client.post("/api/agents", content="{}").status_code, 415)
        self.assertEqual(self.client.post("/api/agents", content="x" * 32769, headers={"Content-Type": "application/json"}).status_code, 413)
        self.assertEqual(self.client.get("/api/agents?limit=51").status_code, 422)

    def test_security_headers_literal_input_and_rate_limit(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        for header in ("content-security-policy", "x-content-type-options", "x-frame-options", "referrer-policy", "permissions-policy"):
            self.assertIn(header, response.headers)
        self.agent("Robert'); DROP TABLE agents;--")
        self.assertEqual(len(self.client.get("/api/agents").json()), 1)
        self.assertEqual(self.client.get("/", headers={"Host": "evil.example"}).status_code, 400)
        for _ in range(240):
            response = self.client.get("/api/providers")
        self.assertEqual(response.status_code, 429)

    def test_seeded_input_fuzz_rejects_invalid_models(self):
        rng = random.Random(7)
        for _ in range(20):
            invalid = "".join(rng.choice(" \n\t<>;'\"") for _ in range(rng.randint(1, 30)))
            result = self.client.post("/api/agents", json={"name": "Fuzz", "provider": "ollama", "model": invalid})
            self.assertEqual(result.status_code, 422)

    def test_missing_cloud_key_rejected_before_start(self):
        ids = [self.agent(provider="openai"), self.agent("Local")]
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            response = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": ids})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/conversations").json(), [])

    def test_edit_agent_preserves_existing_conversation_snapshot(self):
        ids = [self.agent(), self.agent("Second")]
        with patch("app.generate_reply", return_value="Reply"):
            result = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": ids}).json()
            old = self.wait_done(result["id"])
        updated = {"name": "Analyst", "provider": "ollama", "model": "qwen:latest", "system_prompt": "Be analytical."}
        self.assertEqual(self.client.put(f"/api/agents/{ids[0]}", json=updated).status_code, 200)
        self.assertEqual(self.client.get("/api/agents").json()[0]["model"], "qwen:latest")
        self.assertEqual(self.client.get(f'/api/conversations/{result["id"]}').json()["agents"], old["agents"])
        self.assertEqual(self.client.put(f"/api/agents/{ids[0]}", json={**updated, "model": "bad model"}).status_code, 422)
        self.assertEqual(self.client.put("/api/agents/missing", json=updated).status_code, 404)

    def test_ollama_model_discovery_and_failures(self):
        original = self.app.state.client
        self.addCleanup(setattr, self.app.state, "client", original)
        responses = [
            httpx.Response(200, json={"models": [
                {"name": "qwen:latest", "capabilities": ["completion"]},
                {"name": "embedding:latest", "capabilities": ["embedding"]},
                {"name": "older:latest"},
                {"name": "invalid name"},
            ]}),
            httpx.Response(200, json={"models": "invalid"}),
            httpx.Response(503),
        ]
        requests = []

        def handler(request):
            requests.append(request)
            return responses.pop(0)

        self.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"}):
            self.assertEqual(self.client.get("/api/ollama/models").json(), {"models": ["qwen:latest", "older:latest"]})
            self.assertEqual(self.client.get("/api/ollama/models").status_code, 502)
            self.assertEqual(self.client.get("/api/ollama/models").status_code, 503)
        self.assertEqual(requests[0].url.path, "/api/tags")

    def test_agent_urls_drive_discovery_and_conversations(self):
        requests = []

        def handler(request):
            requests.append(str(request.url))
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "local:latest"}]})
            return httpx.Response(200, json={"message": {"content": "Response"}})

        original = self.app.state.client
        self.addCleanup(setattr, self.app.state, "client", original)
        self.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        first = {"name": "One", "provider": "ollama", "model": "local", "ollama_url": "http://localhost:9001/"}
        second = {"name": "Two", "provider": "ollama", "model": "local", "ollama_url": "http://127.0.0.1:9002"}
        one = self.client.post("/api/agents", json=first).json()
        two = self.client.post("/api/agents", json=second).json()
        self.assertEqual(one["ollama_url"], "http://localhost:9001")
        self.assertEqual(self.client.post("/api/ollama/models", json={"url": first["ollama_url"]}).json(), {"models": ["local:latest"]})
        updated = {**first, "ollama_url": "http://localhost:9003"}
        self.assertEqual(self.client.put(f'/api/agents/{one["id"]}', json=updated).json()["ollama_url"], updated["ollama_url"])
        conversation = self.client.post("/api/conversations", json={
            "topic": "Test", "agent_ids": [one["id"], two["id"]], "rounds": 1,
        }).json()
        result = self.wait_done(conversation["id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual([agent["ollama_url"] for agent in result["agents"]], [updated["ollama_url"], second["ollama_url"]])
        self.assertEqual(requests, [
            "http://localhost:9001/api/tags",
            "http://localhost:9003/api/chat",
            "http://127.0.0.1:9002/api/chat",
        ])
        with TestClient(create_app(self.path)) as restarted:
            self.assertEqual(
                [agent["ollama_url"] for agent in restarted.get("/api/agents").json()],
                [updated["ollama_url"], second["ollama_url"]],
            )

    def test_url_validation_rejects_bad_inputs_without_leaking_credentials(self):
        agent = {"name": "A", "provider": "ollama", "model": "model"}
        for url in (
            "http://remote.example", "https://user:secret@example.com", "http://localhost/path",
            "https://example.com?token=secret", "http://localhost:99999", "http://localhost:bad",
            "http://localhost\\@remote.example", "http://localhost/#fragment", "",
        ):
            for path, body in (("/api/agents", {**agent, "ollama_url": url}), ("/api/ollama/models", {"url": url})):
                response = self.client.post(path, json=body)
                self.assertEqual(response.status_code, 422, (path, url))
                self.assertNotIn("secret", response.text)

    def test_existing_database_migration_and_default(self):
        old_path = Path(self.temp.name) / "old.db"
        with closing(sqlite3.connect(old_path)) as db:
            with db:
                db.execute("CREATE TABLE agents (id TEXT PRIMARY KEY, name TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, system_prompt TEXT NOT NULL)")
                db.execute("INSERT INTO agents VALUES (?, ?, ?, ?, ?)", ("a" * 32, "Old", "ollama", "old-model", "Role"))
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://localhost:9004"}):
            with TestClient(create_app(old_path)) as client:
                self.assertIsNone(client.get("/api/agents").json()[0]["ollama_url"])
                self.assertIs(client.get("/api/agents").json()[0]["web_search"], False)
                self.assertEqual(client.get("/api/providers").json()[2]["default_url"], "http://localhost:9004")
                with patch("app.generate_reply", return_value="Reply") as generate:
                    other = client.post("/api/agents", json={"name": "New", "provider": "ollama", "model": "model"}).json()
                    result = client.post("/api/conversations", json={"topic": "Test", "agent_ids": ["a" * 32, other["id"]], "rounds": 1}).json()
                    for _ in range(100):
                        saved = client.get(f'/api/conversations/{result["id"]}').json()
                        if saved["status"] != "running":
                            break
                        time.sleep(.01)
                    self.assertEqual(saved["status"], "completed")
                    self.assertEqual([item["ollama_url"] for item in saved["agents"]], ["http://localhost:9004"] * 2)
                    self.assertEqual(generate.await_count, 2)

    def test_web_search_setting_persists_and_requires_key_to_start(self):
        body = {"name": "Researcher", "provider": "ollama", "model": "model", "web_search": True}
        first = self.client.post("/api/agents", json=body).json()
        second = self.agent("Other")
        self.assertIs(first["web_search"], True)
        self.assertIs(self.client.get("/api/agents").json()[0]["web_search"], True)
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": ""}):
            response = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": [first["id"], second]})
        self.assertEqual(response.status_code, 422)
        self.assertIn("BRAVE_SEARCH_API_KEY", response.text)
        self.assertEqual(self.client.get("/api/conversations").json(), [])
        self.assertEqual(self.client.post("/api/agents", json={**body, "web_search": "true"}).status_code, 422)
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test"}), patch("app.generate_reply", return_value="Reply"):
            result = self.client.post("/api/conversations", json={"topic": "Test", "agent_ids": [first["id"], second], "rounds": 1}).json()
            saved = self.wait_done(result["id"])
        self.assertIs(saved["agents"][0]["web_search"], True)
        self.client.put(f'/api/agents/{first["id"]}', json={**body, "web_search": False})
        with TestClient(create_app(self.path)) as restarted:
            self.assertIs(restarted.get("/api/agents").json()[0]["web_search"], False)
            self.assertIs(restarted.get(f'/api/conversations/{result["id"]}').json()["agents"][0]["web_search"], True)

    def test_invalid_default_url_does_not_expose_credentials(self):
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "https://user:secret@example.com"}):
            providers = self.client.get("/api/providers")
            self.assertIsNone(providers.json()[2]["default_url"])
            self.assertIn("Ollama URL", providers.json()[2]["default_url_error"])
            self.assertNotIn("secret", providers.text)
            response = self.client.get("/api/ollama/models")
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("secret", response.text)


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_web_search_tool_exchange_for_all_providers(self):
        calls = {
            "openai": {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"latest news"}'}},
            ]}}]},
            "claude": {"content": [{"type": "tool_use", "id": "call-1", "name": "web_search", "input": {"query": "latest news"}}]},
            "ollama": {"message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "web_search", "arguments": {"query": "latest news"}}},
            ]}},
        }
        replies = {
            "openai": {"choices": [{"message": {"content": "See https://example.com"}}]},
            "claude": {"content": [{"type": "text", "text": "See https://example.com"}]},
            "ollama": {"message": {"content": "See https://example.com"}},
        }
        for provider in calls:
            with self.subTest(provider=provider):
                requests = []

                def handler(request):
                    requests.append(request)
                    if request.url.host == "api.search.brave.com":
                        return httpx.Response(200, json={"web": {"results": [
                            {"title": "News", "url": "https://example.com", "description": "A useful snippet"},
                        ]}})
                    return httpx.Response(200, json=calls[provider] if len(requests) == 1 else replies[provider])

                agent = {"id": "a", "name": "A", "provider": provider, "model": "model", "system_prompt": "Role", "web_search": True}
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANTHROPIC_API_KEY": "test", "BRAVE_SEARCH_API_KEY": "brave"}):
                    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                        self.assertEqual(await generate_reply(client, agent, "Topic", []), "See https://example.com")
                self.assertEqual(len(requests), 3)
                self.assertEqual(requests[1].url.params["q"], "latest news")
                self.assertEqual(requests[1].headers["X-Subscription-Token"], "brave")
                initial = json.loads(requests[0].content)
                followup = json.loads(requests[2].content)
                self.assertTrue(initial["tools"])
                self.assertIn("A useful snippet", json.dumps(followup["messages"]))
                if provider == "claude":
                    self.assertEqual(followup["messages"][-1]["content"][0]["tool_use_id"], "call-1")
                elif provider == "openai":
                    self.assertEqual(followup["messages"][-1]["tool_call_id"], "call-1")
                else:
                    self.assertEqual(followup["messages"][-1]["tool_name"], "web_search")

    async def test_web_search_failures_and_limit(self):
        agent = {"id": "a", "name": "A", "provider": "openai", "model": "model", "system_prompt": "Role", "web_search": True}
        tool = {"id": "call-1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"news"}'}}
        requests = []

        def handler(request):
            requests.append(request)
            if request.url.host == "api.search.brave.com":
                return httpx.Response(200, json={"web": {"results": []}})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "tool_calls": [tool]}}]})

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "BRAVE_SEARCH_API_KEY": "test"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaisesRegex(ProviderError, "limit of 3"):
                    await generate_reply(client, agent, "Topic", [])
        self.assertEqual(sum(r.url.host == "api.search.brave.com" for r in requests), 3)

        async def run_with_response(search_response):
            def failing_handler(request):
                if request.url.host == "api.search.brave.com":
                    return search_response
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "tool_calls": [tool]}}]})

            with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "BRAVE_SEARCH_API_KEY": "test"}):
                async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
                    with self.assertRaises(ProviderError) as error:
                        await generate_reply(client, agent, "Topic", [])
                    self.assertNotIn("secret", str(error.exception))
                    return str(error.exception)

        self.assertIn("HTTP 401", await run_with_response(httpx.Response(401, json={"secret": "secret"})))
        self.assertIn("invalid response", await run_with_response(httpx.Response(200, json={"web": {"results": "bad"}})))

    async def test_unexpected_and_invalid_tool_calls_are_rejected(self):
        for enabled, arguments in [(False, '{"query":"news"}'), (True, '{"query":""}'), (True, '{"query":1}')]:
            with self.subTest(enabled=enabled, arguments=arguments):
                agent = {"id": "a", "name": "A", "provider": "openai", "model": "model", "system_prompt": "Role", "web_search": enabled}
                reply = {"choices": [{"message": {"tool_calls": [{"id": "1", "function": {"name": "web_search", "arguments": arguments}}]}}]}
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "BRAVE_SEARCH_API_KEY": "test"}):
                    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))) as client:
                        with self.assertRaisesRegex(ProviderError, "invalid response"):
                            await generate_reply(client, agent, "Topic", [])

    async def test_all_provider_payloads_and_response_parsing(self):
        cases = [
            ("openai", {"choices": [{"message": {"content": "OpenAI reply"}}]}, "OpenAI reply"),
            ("claude", {"content": [{"type": "text", "text": "Claude reply"}]}, "Claude reply"),
            ("ollama", {"message": {"content": "Local reply"}}, "Local reply"),
        ]
        for provider, response, expected in cases:
            requests = []

            def handler(request):
                requests.append(request)
                return httpx.Response(200, json=response)

            agent = {"id": "a", "name": "Analyst", "provider": provider, "model": "model", "system_prompt": "Be concise"}
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "ANTHROPIC_API_KEY": "test", "OLLAMA_BASE_URL": "http://127.0.0.1:11434"}):
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    result = await generate_reply(client, agent, "Topic", [])
            self.assertEqual(result, expected)
            payload = json.loads(requests[0].content)
            self.assertEqual(payload["model"], "model")
            self.assertEqual(payload["messages"][-1]["role"], "user")
            if provider != "ollama":
                self.assertEqual(requests[0].url.scheme, "https")
            if provider == "claude":
                self.assertIn("system", payload)
            if provider == "ollama":
                self.assertFalse(payload["stream"])

    async def test_provider_errors_do_not_leak_response(self):
        agent = {"id": "a", "name": "A", "provider": "ollama", "model": "test", "system_prompt": "Test"}
        for status, body in [(401, {"secret": "must-not-leak"}), (200, {"message": {"content": ""}}), (200, {})]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body))) as client:
                with self.assertRaises(ProviderError) as error:
                    await generate_reply(client, agent, "Topic", [])
                self.assertNotIn("must-not-leak", str(error.exception))

    async def test_ollama_missing_model_error_is_actionable(self):
        agent = {"id": "a", "name": "A", "provider": "ollama", "model": "missing", "system_prompt": "Test"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(404, json={"error": "secret"}))) as client:
            with self.assertRaises(ProviderError) as error:
                await generate_reply(client, agent, "Topic", [])
        self.assertIn("missing", str(error.exception))
        self.assertIn("installed model", str(error.exception))
        self.assertNotIn("secret", str(error.exception))

    def test_ollama_url_policy(self):
        for base in ("http://remote.example", "https://user:password@example.com", "file:///tmp", "http://localhost/api"):
            with patch.dict(os.environ, {"OLLAMA_BASE_URL": base}), self.assertRaises(ProviderError):
                ollama_base()


if __name__ == "__main__":
    unittest.main()
