import numpy as np

class StatusManager:
    """
    Adaptive step controller for the lambda scan in scan_lambda.

    At each step, StatusManager decides whether to accept or reject the current
    optimization result based on the change in loss and number of active reactions
    (dim).  It also adjusts lambda and flags whether a lam=0 refinement pass
    should be run for the current reaction count.

    Attributes
    ----------
    lam          : float      – current regularization strength
    lam_amp      : float      – multiplicative factor applied to lam on each accepted step
    lam_end      : float      – scan stops when lam exceeds this value
    status       : str        – outcome of the last update
                                ('accept', 'reject', 'force_accept', 'finish')
    lam_list     : np.ndarray – history of accepted lam values
    dim_list     : np.ndarray – history of accepted dim values
                                (used to detect whether a refinement pass has already
                                been run for the current reaction count)
    retrycount   : int        – number of consecutive rejections
    num_retry    : int        – maximum consecutive rejections before force-accepting
    dim          : int        – reaction count at the last accepted step
    f            : float      – loss at the last accepted step
    should_refine : bool      – True if a lam=0 refinement pass should be run this step
    neq_finetune  : int or None – when set, enables fine-tuning mode: rejects any step
                                  that reduces dim by more than 1 below neq_finetune,
                                  ensuring reactions are pruned one at a time
    """

    def __init__(
        self,
        lam: float = 1E-4,
        lam_amp: float = 10.,
        lam_end: float = 1.,
        num_retry: int = 3,
        neq_finetune = None,
    ):
        """
        Parameters
        ----------
        lam          : float      – initial regularization strength
        lam_amp      : float      – multiplicative step size for lam
        lam_end      : float      – upper bound on lam; scan stops when exceeded
        num_retry    : int        – maximum consecutive rejections before force-accepting
        neq_finetune : int or None – reaction count below which fine-tuning mode is
                                     activated (reactions pruned one at a time)
        """
        self.lam = lam
        self.lam_amp = lam_amp
        self.lam_end = lam_end
        self.status = "start"
        self.lam_list = []
        self.status_list = []
        self.dim_list = []
        self.retrycount = 0
        self.num_retry = num_retry
        self.dim = None
        self.f = np.inf
        self.should_refine = False
        self.neq_finetune = neq_finetune

    def update(self, f, dim) -> None:
        """
        Update status and lambda based on current loss f and dimension dim.

        Parameters:
        f : float
            Current objective function value
        dim : int
            Current number of active parameters (rate constants)
        """
        if self.dim is None:
            self.dim = dim
        elif self.retrycount > self.num_retry: # Force accept if retries exceeded
            self.status = "force_accept"
            self.lam = self.lam * self.lam_amp
            print("status = force_accept")
        elif self.neq_finetune is not None:
            if dim < min(self.dim, self.neq_finetune) -1: # Reject if dimension decreases by more than 1 during fine-tuning; fine-tuning reduces dim step by step (1 at a time)
                self.status = "reject"
                print("status = reject")
        elif f < self.f * 1.5: # Accept if loss change is small
            self.status = "accept"
            print("status = accept")
        elif self.dim - dim > 1 and dim < self.dim * 0.7: # Reject if the change in dimension is too large and loss change is not small
            self.status = "reject"
            print("status = reject")
        else:
            self.status = "accept"
            print("status = accept")
            
        if self.status != "reject" and (dim < 3 or self.lam > self.lam_end): # Finish if dimension is very small or lambda exceeds maximum
            self.status = "finish"
            print("status = finish")
        print("dim: %i -> %i, loss: %.5f => %.5f" % (self.dim, dim, self.f, f))
        
        self.should_refine = False
        if self.lam != 0 and (self.status != "reject"):
            if dim not in self.dim_list:
                self.should_refine = True
                print("refine; dim = %i" % dim)
                print(self.dim_list)
                
        if self.status != "reject": # If accepted, update histories
            self.f = f
            self.dim = dim
            self.dim_list = np.append(self.dim_list, dim)
            print("history of refined dim:", self.dim_list)
            self.lam_list = np.append(self.lam_list, self.lam)

            self.lam = self.lam * self.lam_amp
            self.retrycount = 0
            
        elif self.status == "reject": # If rejected, reduce lambda and increment retry count
            self.lam = np.sqrt(self.lam * self.lam_list[-1])
            self.retrycount += 1
            print("retry count = %i" % self.retrycount)
        
        print("next lam = %.5f" % (self.lam))
