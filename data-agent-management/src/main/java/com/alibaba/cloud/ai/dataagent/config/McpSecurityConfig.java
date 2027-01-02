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
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.RequiredArgsConstructor;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.security.config.annotation.web.reactive.EnableWebFluxSecurity;
import org.springframework.security.config.web.server.SecurityWebFiltersOrder;
import org.springframework.security.web.server.SecurityWebFilterChain;
import org.springframework.security.web.server.authentication.AuthenticationWebFilter;
import org.springframework.security.web.server.util.matcher.ServerWebExchangeMatchers;
import org.springframework.security.web.server.ServerAuthenticationEntryPoint;
import org.springframework.security.web.server.authorization.ServerAccessDeniedHandler;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

import java.util.Map;

@Configuration
@EnableWebFluxSecurity
@RequiredArgsConstructor
public class McpSecurityConfig {

	private final DataAgentProperties properties;

	private final ObjectMapper objectMapper;

	@Bean
	public SecurityWebFilterChain mcpSecurityWebFilterChain(
			org.springframework.security.config.web.server.ServerHttpSecurity http,
			McpApiKeyAuthenticationManager authenticationManager) {
		boolean mcpAuthEnabled = properties.getMcpAuth().isEnabled();
		AuthenticationWebFilter apiKeyFilter = new AuthenticationWebFilter(authenticationManager);
		apiKeyFilter.setRequiresAuthenticationMatcher(ServerWebExchangeMatchers.pathMatchers(protectedPaths()));
		apiKeyFilter.setServerAuthenticationConverter(exchange -> {
			String authorization = exchange.getRequest().getHeaders().getFirst("Authorization");
			String key = authorization != null && authorization.startsWith("Bearer ")
					? authorization.substring("Bearer ".length()).trim()
					: exchange.getRequest().getHeaders().getFirst("X-API-Key");
			return key == null ? Mono.empty()
					: Mono.just(new org.springframework.security.authentication.UsernamePasswordAuthenticationToken("mcp-client",
							key));
		});

		return http.csrf(org.springframework.security.config.web.server.ServerHttpSecurity.CsrfSpec::disable)
			.addFilterAt(apiKeyFilter, SecurityWebFiltersOrder.AUTHENTICATION)
			.authorizeExchange(exchange -> {
				if (mcpAuthEnabled) {
					exchange.pathMatchers(protectedPaths()).authenticated();
				}
				exchange.anyExchange().permitAll();
			})
			.exceptionHandling(exception -> exception.authenticationEntryPoint(authenticationEntryPoint())
					.accessDeniedHandler(accessDeniedHandler()))
			.build();
	}

	private String[] protectedPaths() {
		return properties.getMcpAuth().getPathPrefixes().stream()
				.flatMap(prefix -> java.util.stream.Stream.of(prefix, prefix + "/**"))
				.toArray(String[]::new);
	}

	private ServerAuthenticationEntryPoint authenticationEntryPoint() {
		return (exchange, exception) -> writeError(exchange, HttpStatus.UNAUTHORIZED, "MCP-401", "MCP API Key 无效或缺失");
	}

	private ServerAccessDeniedHandler accessDeniedHandler() {
		return (exchange, exception) -> writeError(exchange, HttpStatus.FORBIDDEN, "MCP-403", "无权调用 MCP 工具");
	}

	private Mono<Void> writeError(ServerWebExchange exchange, HttpStatus status, String code, String message) {
		try {
			byte[] body = objectMapper.writeValueAsBytes(Map.of("success", false, "code", code, "message", message));
			exchange.getResponse().setStatusCode(status);
			exchange.getResponse().getHeaders().setContentType(MediaType.APPLICATION_JSON);
			return exchange.getResponse().writeWith(Mono.just(exchange.getResponse().bufferFactory().wrap(body)));
		}
		catch (Exception exception) {
			return exchange.getResponse().setComplete();
		}
	}

}
