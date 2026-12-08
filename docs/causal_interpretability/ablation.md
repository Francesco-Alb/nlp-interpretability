# Understanding ablation in transformers

## 1. What is ablation?

Ablation is an intervention technique used to investigate the contribution of a component to a model's behaviour. The basic idea is to suppress or remove a selected component during a forward pass and compare the resulting output with the original, unmodified model.

For example, consider a sentiment classifier. If suppressing an attention head changes its prediction from positive to negative, the model is sensitive to that intervention. If suppressing the entire MLP sublayer produces a substantial change, the model is sensitive to the removal of that sublayer's contribution.

Ablation is useful because transformer models contain multiple computational components operating at different levels. Interventions can target entire transformer blocks, individual sublayers, or much smaller internal components.

The central question is:

> What changes in a model's behaviour when a particular computational component is suppressed?

Ablation does not, by itself, establish what a component represents or prove that it implements a particular semantic function. It measures the model's sensitivity to a specified intervention.

## 2. The overall architecture: where can ablation occur?

A transformer is composed of multiple transformer blocks. Each block contains two principal computational sublayers: self-attention and a feed-forward network (MLP).

The following diagram illustrates the main intervention targets within one transformer block.

![Transformer block and ablation targets](./figures/ablation/01_overall_transformer_block.png)

The diagram shows four broad levels:

| Level          | Target                     | What is suppressed?                             |
| -------------- | -------------------------- | ----------------------------------------------- |
| Block          | Entire transformer block   | All block computations                          |
| Sublayer       | Attention or MLP           | One complete sublayer's contribution            |
| Component      | Attention head or MLP unit | A specific internal component                   |
| Representation | Hidden dimensions          | Selected coordinates of a hidden representation |

Input-token masking is a separate, input-level intervention rather than an internal transformer ablation.

An important distinction runs throughout the tutorial: **the target determines what is being suppressed; the intervention determines how it is suppressed.** Zeroing, bypassing and replacing activations are different operations.

## 3. Layer ablation: removing an entire transformer block

> Block-level intervention

Layer ablation suppresses the computation performed by an entire transformer block. A common implementation is to bypass the block by passing its input directly to the next block.

![Layer bypass](./figures/ablation/02_layer_bypass.png)

For example, if a model contains six transformer blocks, bypassing block 3 means that block 4 receives the representation that entered block 3, rather than its processed output.

**Implementation**

A forward hook can replace the block's output with its input:

```python
layer = model.distilbert.transformer.layer[layer_idx]

def bypass_layer(module, inputs, output):
    return inputs[0]

hook = layer.register_forward_hook(bypass_layer)

try:
    logits = model(**model_inputs).logits
finally:
    hook.remove()
```

This example assumes the block returns a tensor and that its first input is the hidden-state tensor. Those assumptions should be checked for the architecture being used.

**What does this intervention tell us?**

It measures how sensitive the model is to removing the complete computation of a particular block. A substantial change suggests that the block's computation contributes to the final prediction.

However, layer bypass is a broad intervention. It removes both attention and MLP computations, as well as the residual and normalisation operations. It cannot establish which of those components accounts for the observed change.

For that, sublayer-level ablation is more informative.

## 4. Attention-sublayer ablation: removing the entire attention contribution

> Sublayer-level intervention

A transformer block's attention sublayer allows each token to incorporate information from other tokens in the sequence. It consists of multiple attention heads whose outputs are combined before being projected back into the model's hidden space.

Attention-sublayer ablation suppresses the output of the entire attention module, while leaving the rest of the transformer block operational.

![Attention sublayer ablation](./figures/ablation/03_attention_sublayer_ablation.png)

The distinction from layer ablation is important. The attention output is suppressed, but the residual pathway and subsequent normalisation remain active. The MLP still processes the resulting representation.

**Implementation**

For a DistilBERT attention module that returns a tuple containing its output tensor:

```python
attention = layer.attention

def ablate_attention(module, inputs, output):    
    return (torch.zeros_like(output[0]),)
    
hook = attention.register_forward_hook(ablate_attention)

try:
    logits = model(**model_inputs).logits
finally:    
    hook.remove()
```

Here, the tuple is preserved because the attention module's output is a tuple. The first element is the attention output tensor.

This example is specific to the inspected output structure. If another implementation returns a tensor directly, the hook should return a tensor instead.

**What does this intervention tell us?**

It measures the contribution of the complete attention sublayer under suppression. If predictions change substantially, the model is sensitive to removing the attention computation at that particular block.

It does not tell us whether all heads contribute equally, or whether one particular head accounts for most of the effect. That requires a more granular intervention.

## 5. Attention-head ablation: suppressing an individual head

> Component-level intervention

Multi-head attention consists of several attention heads operating in parallel. Each head computes attention independently, producing a context representation. Their outputs are concatenated and passed through an output projection.

For a model with hidden size 768 and 12 heads, each head has a dimension of:

$$ d\_{\text{head}} = \frac{768}{12}=64 $$

The concatenated context therefore has 768 dimensions.

Attention-head ablation suppresses one head's contribution while retaining the other heads.

![Attention head ablation](./figures/ablation/04_attention_head_ablation.png)

**Implementation**

There are two common approaches.

The first is to use a model's supported `head_mask` argument, when available:

```python
head_mask = torch.ones(n_layers, n_heads)
head_mask[layer_idx,head_idx] = 0

logits = model( 
    input_ids=input_ids, 
    attention_mask=attention_mask,
    head_mask=head_mask.to(DEVICE)
).logits
```

The second is to intervene directly on the concatenated head context before its output projection. For DistilBERT, this can be done with a forward pre-hook:

```python
head_dim = hidden_size // n_head
sstart = head_idx * head_dim
end = start + head_dim

def ablate_head(module, inputs):    
    context = inputs[0].clone()    
    context[..., start:end] = 0    
    return (context,) + inputs[1:]
    
hook = attention.out_lin.register_forward_pre_hook(ablate_head)

try:    
    logits = model(**model_inputs).logits
finally:    
    hook.remove()
```

The pre-hook modifies the input to the output projection, suppressing the selected head's context slice.

**What does this intervention tell us?**

It measures sensitivity to suppressing one particular attention head. If the prediction changes, that head's contribution matters under the chosen intervention and examples.

However, an individual head's apparent importance may depend on the presence of other heads. Heads can be redundant, complementary or specialised to different contexts. Ablating one head does not establish that it has a unique function.

## 6. MLP-sublayer ablation: removing the entire feed-forward contribution

> Sublayer-level intervention

The MLP, also called the feed-forward network, transforms each token's representation independently of the other token positions. Unlike self-attention, it does not directly mix information across sequence positions.

In DistilBERT, the MLP typically consists of two linear transformations with a nonlinear activation in between:

$$ \text{MLP}(x)=W_2\\,\text{GELU}(W_1x+b_1)+b_2 $$

The first projection expands the hidden representation from 768 to 3072 dimensions. The second projects it back to 768.

MLP-sublayer ablation suppresses the entire output of this computation.

![MLP sublayer ablation](./figures/ablation/05_mlp_sublayer_ablation.png)

**Implementation**

The appropriate target is the complete MLP module:

```python
mlp = layer.ffn

def ablate_mlp(module, inputs, output):
    return torch.zeros_like(output)

hook = mlp.register_forward_hook(ablate_mlp)

try:
    logits = model(**model_inputs).logits
finally:
    hook.remove()
```

This removes the MLP's contribution while retaining the surrounding transformer computation.

Notice that the intervention does not bypass the entire transformer block. Attention has already been computed, and the MLP's output is replaced before the block proceeds to its residual connection and normalisation.

**What does this intervention tell us?**

It measures the sensitivity of the model to removing the complete feed-forward computation at a selected block.

Comparing this result with attention-sublayer ablation can help investigate the relative contributions of the two main computational pathways. It is not, however, a definitive ranking of their importance: their outputs have different roles and their effects interact.

## 7. MLP-unit ablation: suppressing individual intermediate units

> Component-level intervention

The MLP's intermediate representation contains multiple units. In DistilBERT, its width is 3072, meaning that each token is represented by 3072 activation values between the two linear projections.

An individual coordinate in this intermediate activation is commonly called an MLP neuron or unit.

MLP-unit ablation suppresses selected coordinates while leaving the remaining units active.

![MLP unit ablation](./figures/ablation/06_mlp_unit_ablation.png)

**Implementation**

The correct hook target is the activation module, not the entire MLP:

```python
activation = layer.ffn.activation
units_to_ablate = [0, 1, 2, 3]

def ablate_mlp_units(module, inputs, output):
    output = output.clone()
    output[..., units_to_ablate] = 0
    return output

hook = activation.register_forward_hook(ablate_mlp_units)

try:
    logits = model(**model_inputs).logits
finally:
    hook.remove()
```

The hook runs after the activation function and before the second linear projection.

The distinction between the two MLP interventions is therefore:

| Intervention          | Hook target            | Effect                                 |
| --------------------- | ---------------------- | -------------------------------------- |
| MLP-sublayer ablation | `layer.ffn`            | Suppresses the entire MLP output       |
| MLP-unit ablation     | `layer.ffn.activation` | Suppresses selected intermediate units |

**What does this intervention tell us?**

It measures sensitivity to suppressing particular intermediate MLP units. If suppressing a small number of units changes the output, those units contribute to the computation under the tested conditions.

It does not necessarily mean that those units encode a specific concept. Individual units may be polysemantic, redundant or context-dependent.

## 8. Hidden-dimension ablation: suppressing coordinates of the residual representation

Representation-level intervention

Hidden-dimension ablation targets the representation passed between transformer blocks rather than a specific submodule.

In DistilBERT, each token is represented by a 768-dimensional vector at the output of every transformer block. Hidden-dimension ablation suppresses selected coordinates of this vector.

![Hidden dimension ablation](./figures/ablation/07_hidden_dimension_ablation.png)

**Implementation**

The appropriate target is the transformer block's output:

```python
def ablate_hidden_dimensions(module, inputs, output):
    output = output.clone()
    output[..., dimensions_to_ablate] = 0
    return output

hook = layer.register_forward_hook(ablate_hidden_dimensions)

try:
    logits = model(**model_inputs).logits
finally:
    hook.remove()
```

Unlike MLP-unit ablation, this modifies the final hidden representation after the complete block computation. The next transformer block receives the modified representation.

**What does this intervention tell us?**

It measures the sensitivity of downstream computation to selected coordinates of the residual representation.

It is not equivalent to MLP-unit ablation. Although both interventions suppress vector coordinates, they operate on different representations and at different stages of the transformer.

A hidden dimension is also not necessarily a semantically meaningful or independently interpretable feature. Information is typically distributed across multiple dimensions.

## 9. Input-token masking: intervening before the transformer

> Input-level perturbation

Input-token masking differs from the previous interventions because it changes the model's input rather than modifying an internal computation.

For example, a sentence such as:

> The film was surprisingly enjoyable.

can be modified by replacing one token with the model's mask token:

> The film was [MASK] enjoyable.

The model then processes the modified sequence normally.

**Implementation**

```python
masked_ids = input_ids.clone()

masked_ids[0, token_position] = tokenizer.mask_token_id

logits = model(
    input_ids=masked_ids,
    attention_mask=attention_mask
).logits
```

The attention mask remains unchanged because the token is replaced, not removed from the sequence.

**What does this intervention tell us?**

It measures the sensitivity of the prediction to a particular input-token replacement. It can help investigate which words influence the model's output, but it does not directly identify internal computational mechanisms.

It should therefore be distinguished from internal component ablation.

## 10. Putting the interventions together

The different interventions can now be organised according to the computational level they target.

| Target                | Intervention                | Hook location                    |
| --------------------- | --------------------------- | -------------------------------- |
| Transformer block     | Layer ablation              | `layer`                          |
| Attention sublayer    | Attention-sublayer ablation | `layer.attention`                |
| Attention head        | Head ablation               | Head mask or attention internals |
| MLP sublayer          | MLP-sublayer ablation       | `layer.ffn`                      |
| MLP unit              | MLP-unit ablation           | `layer.ffn.activation`           |
| Hidden representation | Hidden-dimension ablation   | `layer` output                   |
| Input sequence        | Token masking               | Input IDs; no hook               |

The hierarchy can be summarised as:

![Ablation hierarchy](./figures/ablation/08_ablation_hierarchy.png)

There is no requirement that every intervention use the same kind of hook. The target module and its output structure determine where and how the intervention should be implemented.

## 11. Practical considerations when implementing hooks

A forward hook runs after a module's forward computation. It receives the module, its inputs and its output. It can return a modified output, which is then passed to the subsequent computation.

```python
def intervention_hook(module, inputs, output):
    modified_output = output.clone()
    # Modify selected activations
    return modified_output
```

A forward pre-hook runs before the module's forward computation. It is useful when the intervention targets the input to a module, as in the attention-head example where the concatenated context is modified before the output projection.

```python
def intervention_pre_hook(module, inputs):
    modified_input = inputs[0].clone()
    # Modify selected input activations
    return (modified_input,) + inputs[1:]
```

A few implementation principles are particularly important:

**Inspect the module first.** Different transformer implementations can return tensors, tuples or structured output objects. A hook must preserve the output structure expected by subsequent operations.

**Clone tensors before modifying them.** This avoids unintended in-place changes to activations used elsewhere in the computation.

**Remove temporary hooks.** Use `try/finally` so that hooks are removed even if inference fails.

**Keep the baseline fixed.** Compare all interventions against the same unmodified model and examples.

**Specify the intervention precisely.** Zeroing an activation, bypassing a module and replacing it with a reference activation are different operations. The experimental description should make clear which one is being performed.

For the purposes of an introductory notebook, these principles are sufficient. More advanced approaches can use mean replacement, resampling, activation patching and other interventions to investigate how components interact.

## 12. Interpreting ablation results

Suppose a sentiment classifier produces the following illustrative results:

| Intervention            | Prediction flip rate |
| ----------------------- | -------------------- |
| Whole transformer block | 35%                  |
| Attention sublayer      | 24%                  |
| Attention head          | 8%                   |
| MLP sublayer            | 29%                  |
| MLP units               | 5%                   |
| Hidden dimensions       | 7%                   |
| Input token             | 12%                  |

These numbers are hypothetical, but they illustrate how results might be interpreted.

A high flip rate after suppressing an entire MLP sublayer would suggest that the model is sensitive to its removal. A much lower flip rate after suppressing four individual MLP units could indicate that the remaining units compensate, or that the selected units make relatively small contributions.

However, the results cannot be interpreted as a straightforward ranking of importance. The interventions differ in scope, the number of suppressed activations and their position in the computation. They may also interact.

A stronger experimental design would repeat component-level ablations across different heads, units, dimensions and layers, ideally with suitable controls and multiple examples. It would also distinguish prediction changes from accuracy changes: a prediction flip can make a correct prediction incorrect, but it can also correct an initially incorrect prediction.

Most importantly, **ablation measures sensitivity to an intervention, not semantic meaning or a complete causal mechanism**. A component that appears unimportant when ablated may still participate in the computation through redundant or distributed representations.

## 13. From ablation to activation patching

Ablation removes or suppresses an activation and measures what changes. Activation patching takes a complementary approach: it replaces an activation in one forward pass with the corresponding activation from another forward pass.

For example, consider two sentences with different sentiment. A clean run processes one sentence, while a corrupted run processes the other. An activation from the clean run can be patched into the corrupted run at a selected layer or component.

If the model's original behaviour is partially restored, this provides evidence that the patched activation contributes to the relevant computation.

![Ablation versus activation patching](./figures/ablation/09_ablation_vs_patching.png)

Patching is a natural next step because it moves from asking what happens when a component is removed to investigating whether a particular activation can restore a behaviour.

It also requires careful experimental controls: the source and recipient examples must be appropriately matched, and a patched computation may itself be unusual.

## 14. Final conceptual checklist

Before implementing an ablation experiment, four questions help determine the correct intervention:

1. **What do you want to suppress?** A complete block, a sublayer, an individual head, an MLP unit, or a representation dimension?
2. **Where does that computation happen?** Identify the corresponding module and its position in the forward pass.
3. **What operation should be applied?** Bypass the module, zero its output, or suppress selected activation coordinates?
4. **What happens downstream?** Determine which residual connections, normalisation operations and subsequent layers remain active.

The most useful principle to retain is that **a transformer is hierarchical, and ablation can target any level of that hierarchy**. A whole-block intervention, a sublayer intervention and an individual-component intervention are not competing definitions of ablation. They are different ways of studying how a model's computation depends on its internal structure.