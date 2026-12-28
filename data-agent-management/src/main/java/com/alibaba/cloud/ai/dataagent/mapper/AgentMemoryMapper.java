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
package com.alibaba.cloud.ai.dataagent.mapper;

import com.alibaba.cloud.ai.dataagent.entity.AgentMemory;
import org.apache.ibatis.annotations.Delete;
import org.apache.ibatis.annotations.Insert;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Options;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Update;

import java.util.List;

@Mapper
public interface AgentMemoryMapper {

	@Insert("""
			INSERT INTO agent_memory (agent_id, thread_id, memory_text, memory_type, importance,
			vector_sync_status, vector_sync_retry_count, create_time)
			VALUES (#{agentId}, #{threadId}, #{memoryText}, #{memoryType}, #{importance},
			#{vectorSyncStatus}, #{vectorSyncRetryCount}, NOW())
			""")
	@Options(useGeneratedKeys = true, keyProperty = "id", keyColumn = "id")
	int insert(AgentMemory memory);

	@Update("""
			UPDATE agent_memory
			SET vector_sync_status = #{status}, vector_sync_retry_count = #{retryCount}
			WHERE id = #{id}
			""")
	int updateVectorSyncState(@Param("id") Long id, @Param("status") Integer status,
			@Param("retryCount") Integer retryCount);

	@Select("""
			SELECT * FROM agent_memory
			WHERE vector_sync_status = 0 AND vector_sync_retry_count < #{maxRetry}
			ORDER BY id ASC
			LIMIT #{limit}
			""")
	List<AgentMemory> selectPendingVectorSync(@Param("maxRetry") int maxRetry, @Param("limit") int limit);

	@Select("""
			SELECT * FROM agent_memory
			WHERE agent_id = #{agentId}
			ORDER BY create_time DESC
			""")
	List<AgentMemory> selectByAgentId(@Param("agentId") Integer agentId);

	@Select("""
			SELECT * FROM agent_memory
			WHERE agent_id = #{agentId}
			ORDER BY create_time DESC
			LIMIT #{limit}
			""")
	List<AgentMemory> selectRecentByAgentId(@Param("agentId") Integer agentId, @Param("limit") int limit);

	@Select("""
			SELECT * FROM agent_memory
			WHERE id = #{id}
			""")
	AgentMemory selectById(@Param("id") Long id);

	@Update("""
			UPDATE agent_memory
			SET last_accessed_at = NOW()
			WHERE id = #{id}
			""")
	int touchLastAccessed(@Param("id") Long id);

	@Delete("""
			DELETE FROM agent_memory
			WHERE id = #{id}
			""")
	int deleteById(@Param("id") Long id);

}
