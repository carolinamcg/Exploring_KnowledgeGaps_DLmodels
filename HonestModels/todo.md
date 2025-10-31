# TODO:

1. Train good softmax model for cifar100.
    * CIFAR100 too hard, I need a bigger CNN (resnet or vgg): https://priyanshwarke2015-ndcs.medium.com/image-classification-with-cnn-model-in-cifar100-dataset-8d4122b75bad
    * Also hard becauce it's in GRAYSCALE!!!
    * OR should I let it be bad and see how the model behaves with training samples when is badly trained?
2. Train Humble model w/ same parameters.
3. Compare performances (eval on test as well).
4. If performance does not decay that much:
    * Do code to eval single, multi or none predictions in test cifar, train cifar and gap (MNIST).
    * If we can detect gaps by this, try with other gap datasets.
5. If it decays, try with cifar10 (maybe it only works for a small number of classes).
    *   if the performance is good w/ cifar10 and we can detect gaps, is it worth it to try to do some class balancing?

6. If the model holds as a good "Honest model", try with a Vision Transformer? WHY is it different? (cause I kind of already tested for mlps and mnist, so I already expect it to work.)

7. Repeat the same for an MLP trained w/ MNIST and evaluated on cifar: does it work?
    * Test other gap datasets (maybe use my train_dataset without 9's and 1's and use the latter as gaps).
8. Check train/test images that were detected as gaps: are they weird?
9. Plot TSNE to check relations between class vectors and input vectors for gaps and non-gaps; for single, multi and none preds; Does it make sense?


# Results for now (1/07/2024):

Trained HumbleModel and cocky model with cnn's and resnet18 encoders. Evaluated on test sets and checked the stats for inference in gap (MNIST train dataset) and train datasets (cifar10)

*   Performance does not decrease in test.
*   ResNet18 model does not show overfit for HumbleModel.
*   Train gap shows only ~50% of samples with no predicitions for the HumbleModels, execpt for the HumbleModel_resnet18 which is even worse: most of the gap samples showed only 1 pred.
*   Mean prediction when predicting one single class decreases inthe HumbleModels, except again for the ResNet18 one.

TODO:
2. Models are not so good: but this shouldn't influence this, rigth? Or should I push it to 100%?
3. Check 0 grads for HumbleModel vs CockyModel.

1. Train L2Norm (and ScalarProj) with Softmax (is this the reason why it's not overfitting? Check also how the inference is 4 gaps)
2. Print gini coefficient for probs in testeval as well... and in inference stats
3. Why are bigger models (Resnet and Vit) still giving mostly one pred for gaps? (think about it)
    * Because of the RC? Try VGG16
    * Because of the custom sigmoid? We need to find tailored values of a and (specially) b
        - Run HumbleModel_resnet18 with lower b (this probably won't work, cause it did not work for vit).
        - Infer what's the best th to define as a prediction or not by a validation set (which th gives best acc for validation, where this validation has also gap samples)
    * Maybe we should not check the probs < th=0.5, but a measure of how close to a uniform distribution are the output probs (e.g: gini coeff, entropy,...). Even if one prob is > 0.5, if it's not mcuh higher than the others, it can be a gap
    * Or maybe it's just that bigger models memorize more patterns and are thus more confident...
3. Why is the unbalanced data not making the training harder for the SIGMOID models?


### L2Norm + Softmax (Hybrid model):
*   From a quick comparison, Hybrid models seem to present the same metrics plots as the "Cocky" one, except for the Loss. This makes sense, since the task is still the same (multi-class classification), but the scale of the logits that go into the loss is different (in L2Norm they're probably smaller, because they're normalized).
*   The loss scale is also different from the respective HumbleModel, as this sums 10 losses per batch element (bigger).
*   Taking into consideration this loss difference, it seems HybridModels already reduce the apparent overfiting, but not completely (specially, for encoder=*cnn_smaller*) and not so much as the respective HumbleModels.
* HybridModels still predict mostly 1 single class for train gap, although the % is lower than the correponding CockyModel
**WHY?** Is it because the multi-label classification tasks (with BCELoss) is more difficult, due to the higher number of predictions and unbalanced classes, therefore not being so prone to memorization and overfitting?
(validation metrics are better, in general, for the HumbleModels but this might be inflated by all those 0s)

### Gini Coefficient

*   For train gap inference, HumbleModels seem to have a lower gini coefficient than the respective CockyModels (higher inequality amongst output probabilities)
*   The min-max range are not always completely non-overlapping, but the [mean-std, mean+std] between Humble and Cocky are.
(could we distinguish the gaps by the distribution of probs, instead of by the number of probs > the th?)
**HOWEVER:**
*   There's no complete separation between test and gap gini ranges per model, even for HumbleModel_resnet18 (which was the one that still predicted mostly one single class for gaps). Thus, this does not serve as a way to distinguish between gaps and non-gaps, when the model insists on 1 single prediction.
-> We only saw separately for each type of prediction (single, multi, none). Would it make a difference to just ignore the probs > th (preds) and look at the overall prob distriburion per sample (gap vs non-gap)? Is it more distributed for gaps? (it does not seem like it, as for single preds in gaps, the ranges are not so different from the test).

Check gini coeffs for train as non-gap as compare to train as gap? -> Does not seem so

# TODO:
* maybe the RC in resnet and transformers are the ones that forbid the Humble and Hybrid versions of the models to predcit all 0's or many 1's --> test w/ big vgg16! 
    * With VGG16, the gap prediction is better for the HumbleModel (~50% of samples had no class predicted). 
    * Still, not the best though! Might it be because a big models without RC also trains worse, has more vanishing gradients?
    * I could try transformers and cnns with gated layers instead...

(27/08/2025)
* Weight initialization and LR might play a role. Papers say higher LR and small norm/variance initial weights promote rich learning vs lazy learning. Maybe these bigger/wider networks are stuck in the lazy regime and, because of that, are still quite certain about the outcomes even when the input is a gap.
    - Tried to increase LR and change initialization to one more compatible with rich learning. It improved inference results in resnet18 for the gap dataset, but it still predict 50/50% of 1 class and none.
    - Maybe I need more to push these bigger models of non-exclusive outputs to the rich regime...


**TODO:** maybe one idea would be to optimize a th value per model to apply on the sigmoid logits, inteasd of always th=0.5 