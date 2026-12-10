import http.cookies
import time
import unittest
from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError

from gateway import app as gateway_app


class _FakeHandler:
    """Just enough of BaseHTTPRequestHandler for the header-reading helpers."""

    def __init__(self, headers: dict[str, str]):
        self.headers = headers


class GatewaySessionTest(unittest.TestCase):
    def setUp(self):
        gateway_app.SESSIONS.clear()

    def test_new_session_round_trips_through_cookie(self):
        token = gateway_app._new_session({"email": "user@example.com", "sub": "abc-123"})
        cookie = http.cookies.SimpleCookie()
        cookie[gateway_app.SESSION_COOKIE] = token
        handler = _FakeHandler({"Cookie": cookie.output(header="").strip()})

        session = gateway_app._session_from_cookie(handler)

        self.assertIsNotNone(session)
        self.assertEqual("user@example.com", session["email"])
        self.assertEqual("abc-123", session["sub"])

    def test_missing_cookie_is_not_a_session(self):
        handler = _FakeHandler({})
        self.assertIsNone(gateway_app._session_from_cookie(handler))

    def test_unknown_cookie_value_is_not_a_session(self):
        cookie = http.cookies.SimpleCookie()
        cookie[gateway_app.SESSION_COOKIE] = "not-a-real-token"
        handler = _FakeHandler({"Cookie": cookie.output(header="").strip()})
        self.assertIsNone(gateway_app._session_from_cookie(handler))

    def test_expired_session_is_evicted_and_rejected(self):
        token = gateway_app._new_session({"email": "user@example.com", "sub": "abc-123"})
        gateway_app.SESSIONS[token]["expires_at"] = time.time() - 1
        cookie = http.cookies.SimpleCookie()
        cookie[gateway_app.SESSION_COOKIE] = token
        handler = _FakeHandler({"Cookie": cookie.output(header="").strip()})

        self.assertIsNone(gateway_app._session_from_cookie(handler))
        self.assertNotIn(token, gateway_app.SESSIONS)


class GatewayUrlBuildingTest(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(
            "os.environ",
            {
                "COGNITO_DOMAIN": "research-agent-123456789012",
                "COGNITO_REGION": "ap-northeast-1",
                "COGNITO_CLIENT_ID": "test-client-id",
                "COGNITO_CLIENT_SECRET": "test-client-secret",
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_cognito_base_url_uses_domain_and_region(self):
        self.assertEqual(
            "https://research-agent-123456789012.auth.ap-northeast-1.amazoncognito.com",
            gateway_app.cognito_base_url(),
        )

    def test_authorize_url_points_back_at_this_hosts_callback(self):
        handler = MagicMock()
        handler.headers = {"Host": "gateway.example.com"}
        url = gateway_app.GatewayHandler._authorize_url(handler)

        self.assertIn("https://research-agent-123456789012.auth.ap-northeast-1.amazoncognito.com/login?", url)
        self.assertIn("redirect_uri=https%3A%2F%2Fgateway.example.com%2Fcallback", url)
        self.assertIn("client_id=test-client-id", url)
        self.assertIn("response_type=code", url)


class GatewayCodeExchangeTest(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(
            "os.environ",
            {
                "COGNITO_DOMAIN": "research-agent-123456789012",
                "COGNITO_REGION": "ap-northeast-1",
                "COGNITO_CLIENT_ID": "test-client-id",
                "COGNITO_CLIENT_SECRET": "test-client-secret",
            },
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_exchange_code_for_claims_calls_token_then_userinfo(self):
        token_response = MagicMock()
        token_response.__enter__.return_value = token_response
        token_response.read.return_value = b'{"access_token": "at-123"}'
        userinfo_response = MagicMock()
        userinfo_response.__enter__.return_value = userinfo_response
        userinfo_response.read.return_value = b'{"sub": "abc-123", "email": "user@example.com"}'

        with patch("urllib.request.urlopen", side_effect=[token_response, userinfo_response]) as urlopen:
            claims = gateway_app._exchange_code_for_claims("auth-code", "https://gateway.example.com/callback")

        self.assertEqual("user@example.com", claims["email"])
        self.assertEqual(2, urlopen.call_count)
        token_request = urlopen.call_args_list[0].args[0]
        self.assertEqual(
            "https://research-agent-123456789012.auth.ap-northeast-1.amazoncognito.com/oauth2/token",
            token_request.full_url,
        )
        userinfo_request = urlopen.call_args_list[1].args[0]
        self.assertEqual("Bearer at-123", userinfo_request.headers["Authorization"])


def _client_error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class SecretsHelpersTest(unittest.TestCase):
    def setUp(self):
        gateway_app._SECRETS_CLIENT = None
        self.addCleanup(setattr, gateway_app, "_SECRETS_CLIENT", None)

    def test_secret_name_is_scoped_under_the_users_sub(self):
        self.assertEqual(
            "research-agent/abc-123/openai",
            gateway_app._secret_name("abc-123", "openai"),
        )

    def test_secret_is_set_true_when_describe_succeeds(self):
        client = MagicMock()
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            self.assertTrue(gateway_app._secret_is_set("abc-123", "openai"))
        client.describe_secret.assert_called_once_with(SecretId="research-agent/abc-123/openai")

    def test_secret_is_set_false_when_not_found(self):
        client = MagicMock()
        client.describe_secret.side_effect = _client_error("ResourceNotFoundException", "DescribeSecret")
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            self.assertFalse(gateway_app._secret_is_set("abc-123", "openai"))

    def test_secret_is_set_reraises_unexpected_errors(self):
        client = MagicMock()
        client.describe_secret.side_effect = _client_error("AccessDeniedException", "DescribeSecret")
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            with self.assertRaises(ClientError):
                gateway_app._secret_is_set("abc-123", "openai")

    def test_upsert_secret_creates_when_new(self):
        client = MagicMock()
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            gateway_app._upsert_secret("abc-123", "openai", "sk-real-key")
        client.create_secret.assert_called_once_with(
            Name="research-agent/abc-123/openai", SecretString="sk-real-key"
        )
        client.put_secret_value.assert_not_called()

    def test_upsert_secret_updates_when_already_exists(self):
        client = MagicMock()
        client.create_secret.side_effect = _client_error("ResourceExistsException", "CreateSecret")
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            gateway_app._upsert_secret("abc-123", "openai", "sk-new-key")
        client.put_secret_value.assert_called_once_with(
            SecretId="research-agent/abc-123/openai", SecretString="sk-new-key"
        )

    def test_upsert_secret_reraises_unexpected_create_errors(self):
        client = MagicMock()
        client.create_secret.side_effect = _client_error("AccessDeniedException", "CreateSecret")
        with patch.object(gateway_app, "_secrets_client", return_value=client):
            with self.assertRaises(ClientError):
                gateway_app._upsert_secret("abc-123", "openai", "sk-new-key")
        client.put_secret_value.assert_not_called()


class SettingsPostBlankFieldTest(unittest.TestCase):
    def test_settings_post_skips_blank_fields_and_only_upserts_filled_ones(self):
        # A blank field means "leave this key alone" -- the form never
        # echoes a saved secret back, so it never sees its own old value.
        session = {"sub": "abc-123", "email": "user@example.com"}
        handler = MagicMock()
        handler.headers = {"Content-Length": "24"}
        handler.rfile.read.return_value = b"openai_api_key=sk-real"

        with patch.object(gateway_app, "_session_from_cookie", return_value=session):
            with patch.object(gateway_app, "_upsert_secret") as upsert:
                gateway_app.GatewayHandler._handle_settings_post(handler)

        upsert.assert_called_once_with("abc-123", "openai", "sk-real")
        handler._redirect.assert_called_once_with("/settings?saved=1")


class HtmlEscapeTest(unittest.TestCase):
    def test_escapes_the_dangerous_characters(self):
        self.assertEqual(
            "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; more",
            gateway_app.html_escape('<script>alert("x")</script> & more'),
        )


if __name__ == "__main__":
    unittest.main()
