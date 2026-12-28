/*
 * Copyright 2024-2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.alibaba.cloud.ai.dataagent.service.rerank;

import org.springframework.ai.document.Document;

import java.util.List;

/**
 * 检索结果重排。RRF 只按排名融合、不看语义，真正相关的候选常被压到后排，重排把它提到前面。
 */
public interface RerankService {

	/**
	 * 按与 query 的相关度对候选文档重排。
	 * @param query 用户查询（重写后的）
	 * @param candidates 待重排的候选文档
	 * @return 重排后的文档列表；实现必须 fail-open，任何异常都返回原候选
	 */
	List<Document> rerank(String query, List<Document> candidates);

}
