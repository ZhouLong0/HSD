from abc import ABC, abstractmethod

class VisionLanguageModel(ABC):
    @abstractmethod
    def infer(
        self,
        video,
        prompt: str,
        max_new_tokens: int = 2048,
        **kwargs
    ) -> str:
        pass

    def infer_text(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        **kwargs
    ) -> str:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement text-only inference."
        )

    def get_next_token_probs(
        self,
        video,
        prompt: str,
        candidate_strings: list,
        **kwargs
    ):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement next-token scoring."
        )

    def get_candidate_sequence_probs(
        self,
        video,
        prompt: str,
        candidate_strings: list,
        **kwargs
    ):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement candidate-sequence scoring."
        )

    def get_most_probable_next_token_text(
        self,
        video,
        prompt: str,
        **kwargs
    ) -> str:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement next-token text inspection."
        )

    def uses_exact_candidate_sequence_probs(
        self,
        candidate_strings: list,
    ) -> bool:
        return False

    def get_top_next_token_candidates(
        self,
        video,
        prompt: str,
        k: int = 10,
        **kwargs
    ):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement next-token candidate inspection."
        )
