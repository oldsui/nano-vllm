from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining_token_budget = self.max_num_batched_tokens - num_batched_tokens
            if remaining_token_budget == 0:
                break

            # Does this sequence still need its KV-cache blocks assigned?
            needs_blocks = not seq.block_table

            # How many prompt tokens still need prefilling?
            if needs_blocks:
                # Count prefix-cache hits; -1 means not enough free blocks.
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens_to_prefill = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # Resuming a chunked prefill; blocks are already allocated.
                num_tokens_to_prefill = seq.num_tokens - seq.num_cached_tokens

            # Chunked prefill is allowed only for the first sequence in a batch;
            # later sequences must fit entirely or be deferred to the next step.
            if num_tokens_to_prefill > remaining_token_budget:
                if scheduled_seqs:
                    break
                num_tokens_to_schedule = remaining_token_budget   # partial prefill
            else:
                num_tokens_to_schedule = num_tokens_to_prefill    # full prefill

            # Allocate only now that this sequence is confirmed to run this
            # step — a deferred sequence must not hold blocks it never uses.
            if needs_blocks:
                self.block_manager.allocate(seq, num_cached_blocks)

            seq.num_scheduled_tokens = num_tokens_to_schedule
            num_batched_tokens += num_tokens_to_schedule
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
