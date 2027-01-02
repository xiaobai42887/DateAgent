/*
 * Copyright 2024-2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 */
package com.alibaba.cloud.ai.dataagent.config;

import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.authority.AuthorityUtils;
import org.springframework.security.authentication.ReactiveAuthenticationManager;
import org.springframework.util.StringUtils;
import reactor.core.publisher.Mono;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;

public class McpApiKeyAuthenticationManager implements ReactiveAuthenticationManager {

	private final DataAgentProperties.McpAuth config;

	public McpApiKeyAuthenticationManager(DataAgentProperties.McpAuth config) {
		this.config = config;
	}

	@Override
	public Mono<Authentication> authenticate(Authentication authentication) {
		String providedKey = String.valueOf(authentication.getCredentials());
		if (!config.isEnabled() || !StringUtils.hasText(config.getApiKey())
				|| !MessageDigest.isEqual(providedKey.getBytes(StandardCharsets.UTF_8),
						config.getApiKey().getBytes(StandardCharsets.UTF_8))) {
			return Mono.error(new BadCredentialsException("Invalid MCP API Key"));
		}
		Authentication authenticated = UsernamePasswordAuthenticationToken.authenticated("mcp-client", null,
				AuthorityUtils.createAuthorityList("ROLE_MCP_CLIENT"));
		return Mono.just(authenticated);
	}

}
