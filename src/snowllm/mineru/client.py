# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import httpx

from .wire import PROTOCOL, pack, unpack


class ModelClient:
    def __init__(self, url, model=None, *, api_key=None, timeout=600, transport=None):
        self.url = url.rstrip('/')
        if self.url.endswith('/v1'):
            self.url = self.url[:-3]
        self.params = {'model': model} if model else {}
        self.http = httpx.Client(timeout=timeout, transport=transport,
                                 headers={'Authorization': f'Bearer {api_key}'} if api_key else {})
        try:
            response = self.http.get(self.url + '/v1/inference', params=self.params)
            response.raise_for_status()
            self.description = response.json()
            if self.description.get('protocol') != PROTOCOL:
                raise ValueError(f'MinerU needs auxiliary protocol {PROTOCOL}. Upgrade both server and adapter')
            self.model = self.description['model']
            self.params = {'model': self.model}
            self.components = self.description['components']
        except BaseException:
            self.close()
            raise

    def close(self):
        self.http.close()

    def infer(self, component, values):
        response = self.http.post(self.url + '/v1/inference/' + component,
                                  params=self.params, content=pack(values),
                                  headers={'Content-Type': 'application/x-npz'})
        response.raise_for_status()
        return unpack(response.content)


class RemoteSession:
    def __init__(self, client, path):
        matches = [name for name, spec in client.components.items()
                   if Path(spec['checkpoint']).name == Path(path).name]
        if len(matches) != 1:
            raise ValueError(f'unsupported remote ONNX model: {Path(path).name}')
        self.client, self.component = client, matches[0]
        self.spec = client.components[self.component]

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in self.spec['inputs']]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in self.spec['outputs']]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=self.spec['metadata'])

    def get_providers(self):
        return ['SnowLLMRemoteExecutionProvider']

    def run(self, output_names, input_feed, run_options=None):
        if set(input_feed) != set(self.spec['inputs']):
            raise ValueError('remote ONNX input names do not match the model')
        result = self.client.infer(self.component, input_feed)
        return [result[name] for name in output_names or self.spec['outputs']]
